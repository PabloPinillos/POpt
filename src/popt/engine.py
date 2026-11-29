"""Portfolio return resampling, Monte Carlo buy-only simulation, and ranking engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math

import numpy as np
import pandas as pd

from popt.config import PERIODS_PER_YEAR, Frequency, PortfolioConfig
from popt.data import MarketDataError, MarketDataProvider, MarketDataset, RiskFreeQuote
from popt.metrics import (
    MetricContext,
    annualized_volatility,
    component_cvar,
    get_return_metric,
    get_risk_metric,
)


@dataclass(frozen=True)
class PortfolioPoint:
    """Risk-return coordinates for a reference or simulated portfolio."""

    label: str
    risk: float
    expected_return: float
    ratio: float | None = None
    volatility: float | None = None
    sharpe: float | None = None


@dataclass(frozen=True)
class TickerAllocation:
    """Per-ticker holding breakdown before and after allocating new EUR cash."""

    ticker: str
    native_currency: str
    latest_price_eur: float
    current_shares: float
    current_value_eur: float
    current_weight: float
    cash_allocated_eur: float
    buy_shares: float
    new_shares: float
    new_value_eur: float
    new_weight: float
    current_cvar_contrib: float = 0.0
    new_cvar_contrib: float = 0.0


@dataclass(frozen=True)
class AllocationCandidate:
    """Highlighted simulated portfolio with full per-ticker buy instructions."""

    key: str
    title: str
    risk: float
    expected_return: float
    ratio: float | None
    volatility: float | None
    sharpe: float | None
    allocations: list[TickerAllocation]


@dataclass
class SimulationResult:
    """Complete output from running portfolio data fetch, metrics, and Monte Carlo."""

    config: PortfolioConfig
    tickers: list[str]
    risk_metric_label: str
    return_metric_label: str
    current_total_eur: float
    cash_eur: float
    post_total_eur: float
    sim_risks: np.ndarray
    sim_returns: np.ndarray
    sim_sharpes: np.ndarray
    sim_cash_weights: np.ndarray
    sim_post_weights: np.ndarray
    current_portfolio: PortfolioPoint | None
    benchmark_portfolio: PortfolioPoint
    risk_free_point: PortfolioPoint
    candidates: dict[str, AllocationCandidate]
    asset_points: dict[str, PortfolioPoint]
    risk_free_quote: RiskFreeQuote | None = None
    warnings: list[str] = field(default_factory=list)


def resample_returns(prices: pd.DataFrame, frequency: Frequency) -> pd.DataFrame:
    """Convert daily price levels into simple period returns for the requested frequency."""
    if frequency == "daily":
        sampled = prices
    elif frequency == "monthly":
        sampled = prices.resample("ME").last().dropna()
    elif frequency == "yearly":
        sampled = prices.resample("YE").last().dropna()
    else:
        raise ValueError(f"Unsupported frequency: {frequency!r}")

    returns = sampled.pct_change().dropna()
    if len(returns) < 2:
        raise ValueError(
            f"Not enough {frequency} return periods ({len(returns)}) to compute statistics. "
            "Increase lookback_years or switch to a finer frequency."
        )
    return returns


def _risk_adjusted_ratio(expected_return: float, risk: float, risk_free_rate: float) -> float | None:
    if risk <= 1e-9 or not math.isfinite(risk):
        return None
    return (expected_return - risk_free_rate) / risk


def _enumerate_bucket_counts(n_assets: int, n_buckets: int) -> np.ndarray:
    """Enumerate all integer compositions of n_buckets across n_assets."""
    total_slots = n_buckets + n_assets - 1
    rows: list[list[int]] = []
    for dividers in itertools.combinations(range(total_slots), n_assets - 1):
        prev = -1
        counts: list[int] = []
        for div in dividers:
            counts.append(div - prev - 1)
            prev = div
        counts.append(total_slots - prev - 1)
        rows.append(counts)
    return np.asarray(rows, dtype=float)


def _sample_cash_weights(
    n_assets: int,
    simulations: int,
    seed: int | None,
    cash_eur: float = 0.0,
    multiple_eur: float = 0.0,
) -> np.ndarray:
    """Generate buy-only cash allocation weights summing to 1 across n_assets."""
    if n_assets == 1:
        return np.ones((simulations if multiple_eur <= 0 else 1, 1), dtype=float)

    rng = np.random.default_rng(seed)

    if multiple_eur > 0 and cash_eur > 0:
        n_full = int(math.floor(cash_eur / multiple_eur + 1e-9))
        remainder = max(0.0, cash_eur - n_full * multiple_eur)
        has_remainder = remainder > 1e-6

        if n_full == 0:
            # Entire cash fits in a single remainder bucket; allocate to one asset
            return np.eye(n_assets, dtype=float)[: min(n_assets, simulations)]

        rem_multiplier = n_assets if has_remainder else 1
        total_compositions = math.comb(n_full + n_assets - 1, n_assets - 1) * rem_multiplier
        if total_compositions <= simulations and total_compositions <= 25000:
            base_cash = _enumerate_bucket_counts(n_assets, n_full) * multiple_eur
            if not has_remainder:
                return base_cash / cash_eur
            variants: list[np.ndarray] = []
            for rem_idx in range(n_assets):
                variant = base_cash.copy()
                variant[:, rem_idx] += remainder
                variants.append(variant)
            return np.vstack(variants) / cash_eur

        rows: list[np.ndarray] = []
        corner_count = min(n_assets, simulations)
        if corner_count > 0:
            rows.append(np.eye(n_assets, dtype=float)[:corner_count])

        remaining = simulations - corner_count
        if remaining > 0:
            uniform_count = remaining // 2
            concentrated_count = remaining - uniform_count
            probs_parts: list[np.ndarray] = []
            if uniform_count > 0:
                probs_parts.append(rng.dirichlet(np.ones(n_assets, dtype=float), size=uniform_count))
            if concentrated_count > 0:
                probs_parts.append(
                    rng.dirichlet(np.full(n_assets, 0.35, dtype=float), size=concentrated_count)
                )
            probs = np.vstack(probs_parts)
            counts = np.asarray([rng.multinomial(n_full, p) for p in probs], dtype=float)
            cash_matrix = counts * multiple_eur
            if has_remainder:
                for row_idx, p_row in enumerate(probs):
                    if row_idx % 2 == 0:
                        rem_col = int(rng.choice(n_assets, p=p_row))
                    else:
                        rem_col = int(rng.integers(0, n_assets))
                    cash_matrix[row_idx, rem_col] += remainder
            rows.append(cash_matrix / cash_eur)
        return np.vstack(rows)

    rows = []

    # Guarantee 100%-in-one-asset corners are explored when simulations >= n_assets
    corner_count = min(n_assets, simulations)
    if corner_count > 0:
        corners = np.eye(n_assets, dtype=float)[:corner_count]
        rows.append(corners)

    remaining = simulations - corner_count
    if remaining > 0:
        uniform_count = remaining // 2
        concentrated_count = remaining - uniform_count
        if uniform_count > 0:
            rows.append(rng.dirichlet(np.ones(n_assets, dtype=float), size=uniform_count))
        if concentrated_count > 0:
            rows.append(rng.dirichlet(np.full(n_assets, 0.35, dtype=float), size=concentrated_count))

    return np.vstack(rows)


def _build_candidate(
    key: str,
    title: str,
    idx: int,
    tickers: list[str],
    dataset: MarketDataset,
    current_shares: np.ndarray,
    latest_prices: np.ndarray,
    current_values: np.ndarray,
    current_total: float,
    cash_eur: float,
    post_total: float,
    sim_cash_weights: np.ndarray,
    sim_post_weights: np.ndarray,
    sim_risks: np.ndarray,
    sim_returns: np.ndarray,
    sim_vols: np.ndarray,
    sim_sharpes: np.ndarray,
    risk_free_rate: float,
    current_cvar_contribs: np.ndarray,
    new_cvar_contribs: np.ndarray,
) -> AllocationCandidate:
    cash_w = sim_cash_weights[idx]
    post_w = sim_post_weights[idx]
    risk = float(sim_risks[idx])
    ret = float(sim_returns[idx])
    vol = float(sim_vols[idx])
    raw_sharpe = float(sim_sharpes[idx])
    sharpe = raw_sharpe if math.isfinite(raw_sharpe) else None
    ratio = _risk_adjusted_ratio(ret, risk, risk_free_rate)

    allocations: list[TickerAllocation] = []
    for i, ticker in enumerate(tickers):
        price = float(latest_prices[i])
        cur_sh = float(current_shares[i])
        cur_val = float(current_values[i])
        cur_wt = (cur_val / current_total) if current_total > 0 else 0.0
        cash_alloc = float(cash_w[i] * cash_eur)
        buy_sh = (cash_alloc / price) if price > 0 else 0.0
        new_sh = cur_sh + buy_sh
        new_val = cur_val + cash_alloc
        new_wt = float(post_w[i])
        allocations.append(
            TickerAllocation(
                ticker=ticker,
                native_currency=dataset.native_currencies.get(ticker, "EUR"),
                latest_price_eur=price,
                current_shares=cur_sh,
                current_value_eur=cur_val,
                current_weight=cur_wt,
                cash_allocated_eur=cash_alloc,
                buy_shares=buy_sh,
                new_shares=new_sh,
                new_value_eur=new_val,
                new_weight=new_wt,
                current_cvar_contrib=float(current_cvar_contribs[i]),
                new_cvar_contrib=float(new_cvar_contribs[i]),
            )
        )

    return AllocationCandidate(
        key=key,
        title=title,
        risk=risk,
        expected_return=ret,
        ratio=ratio,
        volatility=vol,
        sharpe=sharpe,
        allocations=allocations,
    )


def run_simulation(
    config: PortfolioConfig,
    provider: MarketDataProvider,
    force_refresh: bool = False,
) -> SimulationResult:
    """Fetch EUR historical data, compute risk/return metrics, and simulate allocations."""
    cfg = config.normalized()
    if not cfg.holdings:
        raise ValueError("Portfolio holdings cannot be empty.")

    tickers = list(cfg.holdings.keys())
    risk_metric = get_risk_metric(cfg.risk_metric)
    return_metric = get_return_metric(cfg.return_metric)
    periods_per_year = PERIODS_PER_YEAR[cfg.frequency]

    warnings: list[str] = []
    risk_free_quote: RiskFreeQuote | None = None
    if cfg.auto_risk_free:
        treasury_fn = getattr(provider, "get_treasury_risk_free_eur", None)
        if callable(treasury_fn):
            try:
                risk_free_quote = treasury_fn(
                    horizon_years=cfg.horizon_years,
                    lookback_years=cfg.lookback_years,
                    base_currency=cfg.base_currency,
                    force_refresh=force_refresh,
                )
                cfg.risk_free_rate = risk_free_quote.eur_rate
            except MarketDataError as exc:
                warnings.append(
                    f"Could not fetch US Treasury RF ({exc}); using manual rate {cfg.risk_free_rate * 100:.2f}%."
                )

    portfolio_dataset = provider.get_eur_prices(
        tickers=tickers,
        lookback_years=cfg.lookback_years,
        base_currency=cfg.base_currency,
        force_refresh=force_refresh,
    )

    # Score Market on the same overlapping calendar as the portfolio panel.
    # A separate full-history benchmark fetch diverges from Current when
    # zero-share tickers shorten the shared panel (even if Current is 100%
    # the benchmark by weight).
    if cfg.benchmark_ticker in portfolio_dataset.prices_eur.columns:
        benchmark_dataset = MarketDataset(
            prices_eur=portfolio_dataset.prices_eur[[cfg.benchmark_ticker]],
            latest_prices_eur={
                cfg.benchmark_ticker: portfolio_dataset.latest_prices_eur[cfg.benchmark_ticker]
            },
            native_currencies={
                cfg.benchmark_ticker: portfolio_dataset.native_currencies.get(
                    cfg.benchmark_ticker, cfg.base_currency
                )
            },
            warnings=[],
        )
    else:
        benchmark_dataset = provider.get_eur_prices(
            tickers=[cfg.benchmark_ticker],
            lookback_years=cfg.lookback_years,
            base_currency=cfg.base_currency,
            force_refresh=force_refresh,
        )
        aligned_bench = (
            benchmark_dataset.prices_eur[[cfg.benchmark_ticker]]
            .reindex(portfolio_dataset.prices_eur.index)
            .ffill()
            .bfill()
            .dropna()
        )
        if aligned_bench.empty or len(aligned_bench) < 2:
            raise MarketDataError(
                f"Not enough overlapping history between holdings and benchmark "
                f"{cfg.benchmark_ticker}."
            )
        benchmark_dataset = MarketDataset(
            prices_eur=aligned_bench,
            latest_prices_eur={
                cfg.benchmark_ticker: float(aligned_bench[cfg.benchmark_ticker].iloc[-1])
            },
            native_currencies=benchmark_dataset.native_currencies,
            warnings=benchmark_dataset.warnings,
        )

    for w in portfolio_dataset.warnings + benchmark_dataset.warnings:
        if w not in warnings:
            warnings.append(w)

    port_returns_df = resample_returns(portfolio_dataset.prices_eur[tickers], cfg.frequency)
    if cfg.benchmark_ticker in port_returns_df.columns:
        bench_returns_df = port_returns_df[[cfg.benchmark_ticker]]
    else:
        bench_returns_df = resample_returns(
            benchmark_dataset.prices_eur[[cfg.benchmark_ticker]], cfg.frequency
        )
        common_idx = port_returns_df.index.intersection(bench_returns_df.index)
        if len(common_idx) < 2:
            raise MarketDataError(
                f"Not enough overlapping return periods between holdings and benchmark "
                f"{cfg.benchmark_ticker}."
            )
        port_returns_df = port_returns_df.loc[common_idx]
        bench_returns_df = bench_returns_df.loc[common_idx]

    market_returns = bench_returns_df.iloc[:, 0].to_numpy(dtype=float)
    ctx = MetricContext.from_returns(
        port_returns_df,
        periods_per_year=periods_per_year,
        confidence=cfg.cvar_confidence,
        risk_free_rate=cfg.risk_free_rate,
        market_returns=market_returns,
    )
    bench_ctx = MetricContext.from_returns(
        bench_returns_df,
        periods_per_year=periods_per_year,
        confidence=cfg.cvar_confidence,
        risk_free_rate=cfg.risk_free_rate,
        market_returns=market_returns,
    )

    current_shares = np.array([cfg.holdings[t] for t in tickers], dtype=float)
    latest_prices = np.array(
        [portfolio_dataset.latest_prices_eur[t] for t in tickers], dtype=float
    )
    current_values = current_shares * latest_prices
    current_total = float(current_values.sum())
    post_total = current_total + cfg.cash_eur

    if post_total <= 0:
        raise ValueError(
            "Total portfolio value plus new cash must be greater than 0 EUR."
        )

    # Benchmark point (S&P 500 in EUR)
    bench_w = np.ones((1, 1), dtype=float)
    bench_risk = float(risk_metric.fn(bench_w, bench_ctx)[0])
    bench_ret = float(return_metric.fn(bench_w, bench_ctx)[0])
    bench_vol = float(annualized_volatility(bench_w, bench_ctx)[0])
    benchmark_portfolio = PortfolioPoint(
        label=f"Market ({cfg.benchmark_ticker})",
        risk=bench_risk,
        expected_return=bench_ret,
        ratio=_risk_adjusted_ratio(bench_ret, bench_risk, cfg.risk_free_rate),
        volatility=bench_vol,
        sharpe=_risk_adjusted_ratio(bench_ret, bench_vol, cfg.risk_free_rate),
    )

    # Current portfolio point (if user holds > 0 shares)
    current_portfolio: PortfolioPoint | None = None
    if current_total > 0:
        cur_w = (current_values / current_total).reshape(1, -1)
        cur_risk = float(risk_metric.fn(cur_w, ctx)[0])
        cur_ret = float(return_metric.fn(cur_w, ctx)[0])
        cur_vol = float(annualized_volatility(cur_w, ctx)[0])
        current_portfolio = PortfolioPoint(
            label="Current Portfolio",
            risk=cur_risk,
            expected_return=cur_ret,
            ratio=_risk_adjusted_ratio(cur_ret, cur_risk, cfg.risk_free_rate),
            volatility=cur_vol,
            sharpe=_risk_adjusted_ratio(cur_ret, cur_vol, cfg.risk_free_rate),
        )

    # Single-asset reference points
    eye_weights = np.eye(len(tickers), dtype=float)
    asset_risks = risk_metric.fn(eye_weights, ctx)
    asset_returns = return_metric.fn(eye_weights, ctx)
    asset_vols = annualized_volatility(eye_weights, ctx)
    asset_points = {
        ticker: PortfolioPoint(
            label=ticker,
            risk=float(asset_risks[i]),
            expected_return=float(asset_returns[i]),
            ratio=_risk_adjusted_ratio(
                float(asset_returns[i]), float(asset_risks[i]), cfg.risk_free_rate
            ),
            volatility=float(asset_vols[i]),
            sharpe=_risk_adjusted_ratio(
                float(asset_returns[i]), float(asset_vols[i]), cfg.risk_free_rate
            ),
        )
        for i, ticker in enumerate(tickers)
    }

    # Monte Carlo buy-only cash allocation
    if cfg.cash_eur > 0:
        sim_cash_weights = _sample_cash_weights(
            len(tickers),
            cfg.simulations,
            cfg.seed,
            cash_eur=cfg.cash_eur,
            multiple_eur=cfg.multiple_eur,
        )
        sim_post_weights = (current_values[None, :] + sim_cash_weights * cfg.cash_eur) / post_total
    else:
        sim_cash_weights = np.zeros((1, len(tickers)), dtype=float)
        sim_post_weights = (current_values / current_total).reshape(1, -1)

    sim_risks = risk_metric.fn(sim_post_weights, ctx)
    sim_returns = return_metric.fn(sim_post_weights, ctx)
    sim_vols = annualized_volatility(sim_post_weights, ctx)
    vol_mask = sim_vols > 1e-9
    sim_sharpes = np.where(
        vol_mask,
        (sim_returns - cfg.risk_free_rate) / np.where(vol_mask, sim_vols, 1.0),
        np.nan,
    )

    # Rank candidates
    positive_mask = sim_risks > 1e-9
    if np.any(positive_mask):
        scores = np.where(
            positive_mask,
            (sim_returns - cfg.risk_free_rate) / np.where(positive_mask, sim_risks, 1.0),
            -np.inf,
        )
        best_idx = int(np.argmax(scores))
    else:
        best_idx = int(np.argmax(sim_returns - cfg.risk_free_rate))

    if np.any(vol_mask):
        max_sharpe_idx = int(np.argmax(np.where(vol_mask, sim_sharpes, -np.inf)))
    else:
        max_sharpe_idx = int(np.argmax(sim_returns - cfg.risk_free_rate))

    min_risk_idx = int(np.argmin(sim_risks))
    max_ret_idx = int(np.argmax(sim_returns))

    if current_total > 0:
        current_weights = current_values / current_total
        current_cvar_contribs = component_cvar(current_weights, ctx, cfg.risk_metric)
    else:
        current_cvar_contribs = np.zeros(len(tickers), dtype=float)

    candidate_specs = [
        ("best_ratio", "Best Risk-Adjusted", best_idx),
        ("max_sharpe", "Max Sharpe Ratio", max_sharpe_idx),
        ("min_risk", "Minimum Risk", min_risk_idx),
        ("max_return", "Maximum Return", max_ret_idx),
    ]
    candidates = {}
    for key, title, idx in candidate_specs:
        new_cvar_contribs = component_cvar(sim_post_weights[idx], ctx, cfg.risk_metric)
        candidates[key] = _build_candidate(
            key=key,
            title=title,
            idx=idx,
            tickers=tickers,
            dataset=portfolio_dataset,
            current_shares=current_shares,
            latest_prices=latest_prices,
            current_values=current_values,
            current_total=current_total,
            cash_eur=cfg.cash_eur,
            post_total=post_total,
            sim_cash_weights=sim_cash_weights,
            sim_post_weights=sim_post_weights,
            sim_risks=sim_risks,
            sim_returns=sim_returns,
            sim_vols=sim_vols,
            sim_sharpes=sim_sharpes,
            risk_free_rate=cfg.risk_free_rate,
            current_cvar_contribs=current_cvar_contribs,
            new_cvar_contribs=new_cvar_contribs,
        )

    risk_free_point = PortfolioPoint(
        label="Risk-Free Rate",
        risk=0.0,
        expected_return=cfg.risk_free_rate,
        ratio=None,
        volatility=0.0,
        sharpe=0.0,
    )

    return SimulationResult(
        config=cfg,
        tickers=tickers,
        risk_metric_label=risk_metric.label,
        return_metric_label=return_metric.label,
        current_total_eur=current_total,
        cash_eur=cfg.cash_eur,
        post_total_eur=post_total,
        sim_risks=sim_risks,
        sim_returns=sim_returns,
        sim_sharpes=sim_sharpes,
        sim_cash_weights=sim_cash_weights,
        sim_post_weights=sim_post_weights,
        current_portfolio=current_portfolio,
        benchmark_portfolio=benchmark_portfolio,
        risk_free_point=risk_free_point,
        candidates=candidates,
        asset_points=asset_points,
        risk_free_quote=risk_free_quote,
        warnings=warnings,
    )
