"""Tests for SQLite price caching and EUR FX conversion."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from popt.data import SQLitePriceCache, YFinanceProvider


def test_sqlite_cache_hit_and_ttl_expiry(tmp_path: Path) -> None:
    cache = SQLitePriceCache(db_path=tmp_path / "cache.sqlite", ttl_seconds=60)
    dates = pd.date_range("2022-01-03", periods=5, freq="B")
    series = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=dates)

    cache.put("VWCE.DE", series, "EUR", requested_start=date(2022, 1, 1), now_ts=1000.0)

    hit = cache.get("VWCE.DE", required_start=date(2022, 1, 1), now_ts=1030.0)
    assert hit is not None
    cached_series, ccy = hit
    assert ccy == "EUR"
    assert len(cached_series) == 5
    assert cached_series.iloc[-1] == 104.0

    expired = cache.get("VWCE.DE", required_start=date(2022, 1, 1), now_ts=1061.0)
    assert expired is None


def test_yfinance_provider_usd_and_gbp_pence_conversion(tmp_path: Path, monkeypatch) -> None:
    cache = SQLitePriceCache(db_path=tmp_path / "cache.sqlite", ttl_seconds=3600)
    provider = YFinanceProvider(cache=cache)

    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=10, freq="B")
    fake_series = {
        "AAPL": (pd.Series([200.0] * 10, index=dates), "USD"),
        "CSPX.L": (pd.Series([40000.0] * 10, index=dates), "GBp"),  # 400.00 GBP
        "EURUSD=X": (pd.Series([1.25] * 10, index=dates), "FX"),  # 200 USD / 1.25 = 160 EUR
        "EURGBP=X": (pd.Series([0.80] * 10, index=dates), "FX"),  # 400 GBP / 0.80 = 500 EUR
    }

    calls: list[str] = []

    def fake_download(symbol: str, start_date: date, end_date: date):
        calls.append(symbol)
        return fake_series[symbol]

    monkeypatch.setattr(provider, "_download_raw", fake_download)

    dataset = provider.get_eur_prices(["AAPL", "CSPX.L"], lookback_years=1, base_currency="EUR")
    assert abs(dataset.latest_prices_eur["AAPL"] - 160.0) < 1e-6
    assert abs(dataset.latest_prices_eur["CSPX.L"] - 500.0) < 1e-6
    assert dataset.native_currencies["AAPL"] == "USD"
    assert dataset.native_currencies["CSPX.L"] == "GBp"

    # Second call should hit SQLite cache with zero downloads
    calls.clear()
    cached_ds = provider.get_eur_prices(["AAPL", "CSPX.L"], lookback_years=1, base_currency="EUR")
    assert calls == []
    assert abs(cached_ds.latest_prices_eur["AAPL"] - 160.0) < 1e-6


def test_treasury_risk_free_eur_exact_and_interpolated(tmp_path: Path, monkeypatch) -> None:
    cache = SQLitePriceCache(db_path=tmp_path / "cache.sqlite", ttl_seconds=3600)
    provider = YFinanceProvider(cache=cache)

    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=20, freq="B")
    # Flat FX at 1.10 -> fx_annual_adjustment = 0.0, spot_fx = 1.10
    fx_series = pd.Series([1.10] * 20, index=dates)
    fake_series = {
        "^FVX": (pd.Series([4.0] * 20, index=dates), "USD"),
        "^TNX": (pd.Series([5.0] * 20, index=dates), "USD"),
        "EURUSD=X": (fx_series, "FX"),
    }

    monkeypatch.setattr(provider, "_download_raw", lambda sym, s, e: fake_series[sym])

    q10 = provider.get_treasury_risk_free_eur(horizon_years=10, lookback_years=1, base_currency="EUR")
    assert q10.treasury_ticker == "^TNX"
    assert abs(q10.usd_yield - 0.05) < 1e-9
    assert abs(q10.spot_fx - 1.10) < 1e-6
    assert abs(q10.eur_rate - 0.05) < 1e-6

    # 7.5y is halfway between 5y (4%) and 10y (5%) -> 4.5%
    q7 = provider.get_treasury_risk_free_eur(horizon_years=7, lookback_years=1, base_currency="EUR")
    assert q7.treasury_ticker == "^FVX..^TNX"
    assert abs(q7.usd_yield - 0.044) < 1e-6
