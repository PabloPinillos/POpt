"""Market data fetching, SQLite caching, and EUR currency conversion."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import time
from typing import Protocol

import pandas as pd
import yfinance as yf


class MarketDataError(RuntimeError):
    """Raised when market or FX data cannot be retrieved."""


@dataclass(frozen=True)
class RiskFreeQuote:
    """US Treasury yield for an investment horizon converted to base_currency."""

    horizon_years: int
    treasury_ticker: str
    usd_yield: float
    spot_fx: float
    fx_annual_adjustment: float
    eur_rate: float


@dataclass
class MarketDataset:
    """EUR-denominated aligned historical prices and metadata."""

    prices_eur: pd.DataFrame
    latest_prices_eur: dict[str, float]
    native_currencies: dict[str, str]
    warnings: list[str] = field(default_factory=list)


class MarketDataProvider(Protocol):
    """Protocol for pluggable financial market data providers."""

    def get_eur_prices(
        self,
        tickers: list[str],
        lookback_years: int,
        base_currency: str = "EUR",
        force_refresh: bool = False,
    ) -> MarketDataset:
        """Fetch historical prices converted to base_currency."""
        ...


class SQLitePriceCache:
    """Lightweight SQLite cache for daily historical prices and ticker currencies."""

    def __init__(
        self,
        db_path: Path | None = None,
        ttl_seconds: int = 12 * 3600,
    ) -> None:
        self.db_path = db_path or (Path.home() / ".cache" / "popt" / "market_cache.sqlite")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ticker_meta (
                    symbol TEXT PRIMARY KEY,
                    currency TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    end_date TEXT NOT NULL,
                    fetched_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_prices (
                    symbol TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    PRIMARY KEY (symbol, trade_date)
                )
                """
            )

    def get(
        self,
        symbol: str,
        required_start: date,
        now_ts: float | None = None,
    ) -> tuple[pd.Series, str] | None:
        """Return cached (price_series, currency) if fresh and covering required_start."""
        now = time.time() if now_ts is None else now_ts
        with self._connect() as conn:
            row = conn.execute(
                "SELECT currency, start_date, end_date, fetched_at FROM ticker_meta WHERE symbol = ?",
                (symbol,),
            ).fetchone()
            if row is None:
                return None
            currency, cached_start_str, _cached_end_str, fetched_at = row
            if (now - float(fetched_at)) > self.ttl_seconds:
                return None

            cached_start = date.fromisoformat(cached_start_str)
            # Allow a 10-day calendar slack for weekends/holidays at start of lookback
            if cached_start > (required_start + timedelta(days=10)):
                return None

            rows = conn.execute(
                """
                SELECT trade_date, close_price
                FROM daily_prices
                WHERE symbol = ? AND trade_date >= ?
                ORDER BY trade_date ASC
                """,
                (symbol, required_start.isoformat()),
            ).fetchall()

        if not rows:
            return None

        dates = pd.to_datetime([r[0] for r in rows])
        values = [float(r[1]) for r in rows]
        series = pd.Series(values, index=dates, name=symbol, dtype=float)
        return series, str(currency)

    def put(
        self,
        symbol: str,
        series: pd.Series,
        currency: str,
        requested_start: date,
        now_ts: float | None = None,
    ) -> None:
        """Store daily price series and currency metadata."""
        if series.empty:
            return
        now = time.time() if now_ts is None else now_ts
        clean = series.dropna().sort_index()
        records = [
            (symbol, idx.strftime("%Y-%m-%d"), float(val))
            for idx, val in clean.items()
        ]
        # Store requested_start so assets with shorter listing histories aren't re-fetched every run
        meta_start = min(requested_start, clean.index[0].date()).isoformat()
        meta_end = clean.index[-1].date().isoformat()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ticker_meta(symbol, currency, start_date, end_date, fetched_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (symbol, currency, meta_start, meta_end, float(now)),
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO daily_prices(symbol, trade_date, close_price)
                VALUES (?, ?, ?)
                """,
                records,
            )


class YFinanceProvider:
    """Yahoo Finance market data provider with SQLite caching and EUR FX conversion."""

    TREASURY_TENORS: tuple[tuple[float, str], ...] = (
        (0.25, "^IRX"),
        (5.0, "^FVX"),
        (10.0, "^TNX"),
        (30.0, "^TYX"),
    )

    def __init__(self, cache: SQLitePriceCache | None = None) -> None:
        self.cache = cache or SQLitePriceCache()

    def _download_raw(self, symbol: str, start_date: date, end_date: date) -> tuple[pd.Series, str]:
        """Download daily adjusted close series and currency from Yahoo Finance."""
        ticker = yf.Ticker(symbol)
        # Pad start by a few days so holidays at the boundary still have a prior point
        fetch_start = (start_date - timedelta(days=7)).isoformat()
        fetch_end = (end_date + timedelta(days=1)).isoformat()

        hist = ticker.history(start=fetch_start, end=fetch_end, interval="1d", auto_adjust=True)
        if hist is None or hist.empty or "Close" not in hist.columns:
            raise MarketDataError(f"No historical price data returned for ticker '{symbol}'.")

        series = hist["Close"].dropna().astype(float)
        if series.empty:
            raise MarketDataError(f"Empty close price series for ticker '{symbol}'.")

        idx = pd.to_datetime(series.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        series.index = idx.normalize()
        series = series[~series.index.duplicated(keep="last")].sort_index()
        series.name = symbol

        currency = "USD"
        try:
            fast_info = ticker.fast_info
            if fast_info and fast_info.get("currency"):
                currency = str(fast_info["currency"])
            else:
                info = ticker.info or {}
                if info.get("currency"):
                    currency = str(info["currency"])
        except Exception:
            # Fallback to USD if metadata endpoint throttles; FX suffix check handles '=X'
            if symbol.endswith("=X"):
                currency = "FX"

        return series, currency

    def _get_symbol_series(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
        force_refresh: bool,
    ) -> tuple[pd.Series, str]:
        if not force_refresh:
            cached = self.cache.get(symbol, start_date)
            if cached is not None:
                return cached

        series, currency = self._download_raw(symbol, start_date, end_date)
        self.cache.put(symbol, series, currency, requested_start=start_date)
        return series, currency

    def _get_fx_to_base(
        self,
        source_currency: str,
        base_currency: str,
        start_date: date,
        end_date: date,
        force_refresh: bool,
    ) -> pd.Series:
        """Return multiplier series such that price_source * multiplier = price_base."""
        if source_currency == base_currency:
            return pd.Series(dtype=float)

        # Primary convention: EURUSD=X quotes USD per 1 EUR -> multiply by 1 / rate
        direct_pair = f"{base_currency}{source_currency}=X"
        try:
            fx_series, _ = self._get_symbol_series(direct_pair, start_date, end_date, force_refresh)
            if not fx_series.empty and (fx_series > 0).all():
                return 1.0 / fx_series
        except MarketDataError:
            pass

        # Inverse convention: USDEUR=X quotes EUR per 1 USD -> multiply by rate
        inverse_pair = f"{source_currency}{base_currency}=X"
        try:
            fx_series, _ = self._get_symbol_series(inverse_pair, start_date, end_date, force_refresh)
            if not fx_series.empty and (fx_series > 0).all():
                return fx_series
        except MarketDataError:
            pass

        raise MarketDataError(
            f"Could not fetch FX conversion rate between {source_currency} and {base_currency}."
        )

    def get_eur_prices(
        self,
        tickers: list[str],
        lookback_years: int,
        base_currency: str = "EUR",
        force_refresh: bool = False,
    ) -> MarketDataset:
        """Fetch historical daily close prices converted to base_currency (EUR by default)."""
        unique_tickers = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
        if not unique_tickers:
            raise MarketDataError("At least one ticker symbol is required.")

        end_date = datetime.now(timezone.utc).date()
        # Add 7 calendar days buffer before exact N-year lookback so first return period aligns
        start_date = date(end_date.year - lookback_years, end_date.month, min(end_date.day, 28))

        raw_series_map: dict[str, pd.Series] = {}
        native_currencies: dict[str, str] = {}
        fx_cache: dict[str, pd.Series] = {}
        warnings: list[str] = []

        for symbol in unique_tickers:
            series, currency = self._get_symbol_series(symbol, start_date, end_date, force_refresh)
            native_currencies[symbol] = currency

            effective_currency = currency
            if currency in {"GBp", "GBX"}:
                series = series / 100.0
                effective_currency = "GBP"

            if effective_currency != base_currency:
                if effective_currency not in fx_cache:
                    fx_cache[effective_currency] = self._get_fx_to_base(
                        effective_currency,
                        base_currency,
                        start_date,
                        end_date,
                        force_refresh,
                    )
                fx_mult = fx_cache[effective_currency]
                aligned_fx = fx_mult.reindex(series.index).ffill().bfill()
                series = series * aligned_fx

            # Trim strictly to requested lookback start
            trimmed = series[series.index >= pd.Timestamp(start_date)]
            if trimmed.empty:
                trimmed = series
            raw_series_map[symbol] = trimmed

            actual_span_days = (trimmed.index[-1] - trimmed.index[0]).days
            expected_span_days = lookback_years * 365
            if actual_span_days < expected_span_days - 90:
                warnings.append(
                    f"{symbol} only has ~{actual_span_days / 365.25:.1f} years of history "
                    f"(requested {lookback_years}y); overlapping dates will be used."
                )

        # Align all tickers onto common trading dates (forward-fill minor exchange calendar gaps,
        # then drop leading dates before all assets have history)
        df = pd.DataFrame(raw_series_map).sort_index().ffill().dropna()
        if df.empty or len(df) < 2:
            raise MarketDataError(
                "Not enough overlapping historical dates across selected tickers to compute returns."
            )

        latest_prices = {col: float(df[col].iloc[-1]) for col in df.columns}
        return MarketDataset(
            prices_eur=df,
            latest_prices_eur=latest_prices,
            native_currencies=native_currencies,
            warnings=warnings,
        )

    def get_treasury_risk_free_eur(
        self,
        horizon_years: int,
        lookback_years: int,
        base_currency: str = "EUR",
        force_refresh: bool = False,
    ) -> RiskFreeQuote:
        """Fetch US Treasury yield matching horizon_years and convert to base_currency via FX."""
        end_date = datetime.now(timezone.utc).date()
        yield_start = end_date - timedelta(days=30)
        target_t = float(horizon_years)

        def _latest_yield(symbol: str) -> float:
            series, _ = self._get_symbol_series(symbol, yield_start, end_date, force_refresh)
            return float(series.iloc[-1]) / 100.0

        tenors = self.TREASURY_TENORS
        if target_t <= tenors[0][0]:
            ticker_label = tenors[0][1]
            usd_yield = _latest_yield(tenors[0][1])
        elif target_t >= tenors[-1][0]:
            ticker_label = tenors[-1][1]
            usd_yield = _latest_yield(tenors[-1][1])
        else:
            exact = next(((t, sym) for t, sym in tenors if abs(target_t - t) < 1e-6), None)
            if exact is not None:
                ticker_label = exact[1]
                usd_yield = _latest_yield(exact[1])
            else:
                lo_t, lo_sym = tenors[0]
                hi_t, hi_sym = tenors[-1]
                for (t0, s0), (t1, s1) in zip(tenors, tenors[1:]):
                    if t0 <= target_t <= t1:
                        lo_t, lo_sym = t0, s0
                        hi_t, hi_sym = t1, s1
                        break
                y_lo = _latest_yield(lo_sym)
                y_hi = _latest_yield(hi_sym)
                frac = (target_t - lo_t) / (hi_t - lo_t)
                usd_yield = y_lo + frac * (y_hi - y_lo)
                ticker_label = f"{lo_sym}..{hi_sym}"

        if base_currency == "USD":
            return RiskFreeQuote(
                horizon_years=horizon_years,
                treasury_ticker=ticker_label,
                usd_yield=usd_yield,
                spot_fx=1.0,
                fx_annual_adjustment=0.0,
                eur_rate=usd_yield,
            )

        fx_start = date(end_date.year - lookback_years, end_date.month, min(end_date.day, 28))
        fx_mult = self._get_fx_to_base("USD", base_currency, fx_start, end_date, force_refresh)
        fx_mult = fx_mult[fx_mult.index >= pd.Timestamp(fx_start)].dropna()
        if len(fx_mult) < 2:
            raise MarketDataError("Insufficient FX history to convert US Treasury yield to EUR.")

        spot_mult = float(fx_mult.iloc[-1])
        start_mult = float(fx_mult.iloc[0])
        spot_fx = 1.0 / spot_mult if spot_mult > 0 else 1.0
        span_years = max((fx_mult.index[-1] - fx_mult.index[0]).days / 365.25, 1.0 / 252.0)
        fx_adj = (spot_mult / start_mult) ** (1.0 / span_years) - 1.0
        eur_rate = (1.0 + usd_yield) * (1.0 + fx_adj) - 1.0

        return RiskFreeQuote(
            horizon_years=horizon_years,
            treasury_ticker=ticker_label,
            usd_yield=usd_yield,
            spot_fx=spot_fx,
            fx_annual_adjustment=fx_adj,
            eur_rate=eur_rate,
        )
