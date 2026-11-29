"""Tests for resampling, buy-only Monte Carlo engine, and Matplotlib export."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from popt.charts import export_matplotlib_png, export_plotly_html, render_matplotlib_pil
from popt.config import PortfolioConfig
from popt.data import MarketDataset
from popt.engine import resample_returns, run_simulation


class FakeProvider:
    """Deterministic synthetic market data provider for engine & TUI tests."""

    def __init__(self) -> None:
        dates = pd.date_range("2021-01-01", periods=1260, freq="B")
        rng = np.random.default_rng(99)
        ret_a = rng.normal(0.0005, 0.010, size=len(dates))
        ret_b = rng.normal(0.0003, 0.007, size=len(dates))
        ret_c = rng.normal(0.0002, 0.004, size=len(dates))
        ret_bench = rng.normal(0.00045, 0.011, size=len(dates))

        self._df = pd.DataFrame(
            {
                "VWCE.DE": 100.0 * np.cumprod(1.0 + ret_a),
                "AAPL": 150.0 * np.cumprod(1.0 + ret_b),
                "GLD": 180.0 * np.cumprod(1.0 + ret_c),
                "^GSPC": 4000.0 * np.cumprod(1.0 + ret_bench),
            },
            index=dates,
        )
        self._ccy = {"VWCE.DE": "EUR", "AAPL": "USD", "GLD": "USD", "^GSPC": "USD"}

    def get_eur_prices(
        self,
        tickers: list[str],
        lookback_years: int,
        base_currency: str = "EUR",
        force_refresh: bool = False,
    ) -> MarketDataset:
        sub = self._df[tickers].copy()
        latest = {t: float(sub[t].iloc[-1]) for t in tickers}
        ccy = {t: self._ccy.get(t, "EUR") for t in tickers}
        return MarketDataset(prices_eur=sub, latest_prices_eur=latest, native_currencies=ccy)


def test_resample_frequencies() -> None:
    provider = FakeProvider()
    prices = provider.get_eur_prices(["VWCE.DE", "AAPL"], lookback_years=5).prices_eur
    assert len(resample_returns(prices, "daily")) > 1000
    assert 40 <= len(resample_returns(prices, "monthly")) <= 65
    assert 3 <= len(resample_returns(prices, "yearly")) <= 6


def test_buy_only_simulation_with_zero_share_candidate(tmp_path: Path) -> None:
    cfg = PortfolioConfig(
        holdings={"VWCE.DE": 10.0, "AAPL": 2.0, "GLD": 0.0},
        cash_eur=1000.0,
        lookback_years=5,
        frequency="daily",
        simulations=300,
        seed=42,
    )
    provider = FakeProvider()
    res = run_simulation(cfg, provider)

    assert len(res.sim_risks) == 300
    assert len(res.sim_sharpes) == 300
    assert res.current_portfolio is not None
    assert res.current_portfolio.sharpe is not None
    assert res.benchmark_portfolio.sharpe is not None
    assert "max_sharpe" in res.candidates
    max_sh = res.candidates["max_sharpe"]
    assert max_sh.sharpe is not None
    assert max_sh.sharpe >= (res.candidates["best_ratio"].sharpe or -1e9) - 1e-12
    assert abs(res.post_total_eur - (res.current_total_eur + 1000.0)) < 1e-6

    best = res.candidates["best_ratio"]
    total_cash_spent = sum(a.cash_allocated_eur for a in best.allocations)
    assert abs(total_cash_spent - 1000.0) < 1e-5
    for alloc in best.allocations:
        assert alloc.cash_allocated_eur >= -1e-9
        assert alloc.new_shares >= alloc.current_shares - 1e-9

    # Candidate ticker GLD (0 initial shares) must have received cash in at least one corner sim
    gld_idx = res.tickers.index("GLD")
    assert res.sim_cash_weights[:, gld_idx].max() > 0.99

    png_path = export_matplotlib_png(res, tmp_path / "frontier.png")
    assert png_path.exists()
    assert png_path.stat().st_size > 1000

    pil_img = render_matplotlib_pil(res, selected_candidate="max_sharpe")
    assert pil_img.size[0] > 400 and pil_img.size[1] > 200

    html_path = export_plotly_html(res, tmp_path / "frontier.html", selected_candidate="max_sharpe")
    assert html_path.exists()
    assert "Portfolio Allocation Frontier" in html_path.read_text(encoding="utf-8")


def test_capm_return_metric_runs_end_to_end() -> None:
    cfg = PortfolioConfig(
        holdings={"VWCE.DE": 10.0, "AAPL": 2.0, "GLD": 0.0},
        cash_eur=500.0,
        lookback_years=5,
        frequency="daily",
        risk_metric="parametric_cvar",
        return_metric="capm",
        auto_risk_free=False,
        risk_free_rate=0.03,
        benchmark_ticker="^GSPC",
        simulations=100,
        seed=5,
    )
    res = run_simulation(cfg, FakeProvider())
    assert res.return_metric_label == "CAPM Expected Return"
    assert res.current_portfolio is not None
    # Market point under CAPM is E[R_m] (beta=1)
    assert math.isfinite(res.benchmark_portfolio.expected_return)
    assert math.isfinite(res.current_portfolio.expected_return)
    assert np.all(np.isfinite(res.sim_returns))


def test_allocation_cvar_contributions_sum_to_portfolio_risk() -> None:
    cfg = PortfolioConfig(
        holdings={"VWCE.DE": 10.0, "AAPL": 2.0, "GLD": 0.0},
        cash_eur=1000.0,
        lookback_years=5,
        frequency="daily",
        risk_metric="parametric_cvar",
        return_metric="cagr",
        auto_risk_free=False,
        simulations=200,
        seed=3,
    )
    res = run_simulation(cfg, FakeProvider())
    assert res.current_portfolio is not None
    cur_sum = sum(a.current_cvar_contrib for a in res.candidates["best_ratio"].allocations)
    assert abs(cur_sum - res.current_portfolio.risk) < 1e-9

    for cand in res.candidates.values():
        new_sum = sum(a.new_cvar_contrib for a in cand.allocations)
        assert abs(new_sum - cand.risk) < 1e-9


def test_current_matches_market_when_only_benchmark_held() -> None:
    """Zero-share tickers must not pull Current off Market when weight is 100% benchmark."""

    class UnevenHistoryProvider:
        def get_eur_prices(
            self,
            tickers: list[str],
            lookback_years: int,
            base_currency: str = "EUR",
            force_refresh: bool = False,
        ) -> MarketDataset:
            full_dates = pd.date_range("2018-01-01", periods=2000, freq="B")
            short_dates = full_dates[-500:]
            rng = np.random.default_rng(7)
            bench = 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.01, size=len(full_dates)))
            short_asset = 50.0 * np.cumprod(
                1.0 + rng.normal(0.0002, 0.02, size=len(short_dates))
            )
            frames: dict[str, pd.Series] = {}
            for t in tickers:
                if t == "^GSPC":
                    frames[t] = pd.Series(bench, index=full_dates, name=t)
                else:
                    frames[t] = pd.Series(short_asset, index=short_dates, name=t)
            df = pd.DataFrame(frames).sort_index().ffill().dropna()
            latest = {t: float(df[t].iloc[-1]) for t in tickers}
            ccy = {t: "USD" if t != "VWCE.DE" else "EUR" for t in tickers}
            return MarketDataset(prices_eur=df, latest_prices_eur=latest, native_currencies=ccy)

    cfg = PortfolioConfig(
        holdings={"^GSPC": 10.0, "VWCE.DE": 0.0},
        cash_eur=0.0,
        lookback_years=8,
        frequency="daily",
        risk_metric="parametric_cvar",
        return_metric="cagr",
        auto_risk_free=False,
        simulations=10,
        seed=1,
    )
    res = run_simulation(cfg, UnevenHistoryProvider())
    assert res.current_portfolio is not None
    assert abs(res.current_portfolio.risk - res.benchmark_portfolio.risk) < 1e-12
    assert abs(res.current_portfolio.expected_return - res.benchmark_portfolio.expected_return) < 1e-12
    assert abs((res.current_portfolio.volatility or 0.0) - (res.benchmark_portfolio.volatility or 0.0)) < 1e-12


def test_zero_cash_and_all_cash_edge_cases() -> None:
    provider = FakeProvider()

    # Zero new cash
    cfg_no_cash = PortfolioConfig(holdings={"VWCE.DE": 5.0, "AAPL": 1.0}, cash_eur=0.0, simulations=100)
    res_no_cash = run_simulation(cfg_no_cash, provider)
    assert len(res_no_cash.sim_risks) == 1
    assert res_no_cash.current_portfolio is not None
    assert abs(res_no_cash.sim_risks[0] - res_no_cash.current_portfolio.risk) < 1e-9

    # Starting from 0 shares with cash only
    cfg_all_cash = PortfolioConfig(holdings={"VWCE.DE": 0.0, "AAPL": 0.0}, cash_eur=2000.0, simulations=50)
    res_all_cash = run_simulation(cfg_all_cash, provider)
    assert res_all_cash.current_portfolio is None
    assert res_all_cash.current_total_eur == 0.0
    assert res_all_cash.post_total_eur == 2000.0


def test_bucketed_cash_allocations_exact_and_sampled() -> None:
    provider = FakeProvider()

    # 3 assets with 10% buckets -> C(10 + 3 - 1, 2) = 66 exact combinations
    cfg_exact = PortfolioConfig(
        holdings={"VWCE.DE": 10.0, "AAPL": 2.0, "GLD": 0.0},
        cash_eur=1000.0,
        bucket_size_pct=10.0,
        simulations=500,
    )
    res_exact = run_simulation(cfg_exact, provider)
    assert len(res_exact.sim_cash_weights) == 66
    # Every weight must be an exact multiple of 0.10
    scaled = res_exact.sim_cash_weights * 10.0
    assert np.allclose(scaled, np.round(scaled), atol=1e-9)
    for alloc in res_exact.candidates["best_ratio"].allocations:
        buckets = alloc.cash_allocated_eur / 100.0
        assert abs(buckets - round(buckets)) < 1e-6

    # Large combinatorial space (1% buckets across 3 assets = 5151 > 200) uses Multinomial sampling
    cfg_sampled = PortfolioConfig(
        holdings={"VWCE.DE": 10.0, "AAPL": 2.0, "GLD": 0.0},
        cash_eur=1000.0,
        bucket_size_pct=1.0,
        simulations=200,
    )
    res_sampled = run_simulation(cfg_sampled, provider)
    assert len(res_sampled.sim_cash_weights) == 200
    scaled_1pct = res_sampled.sim_cash_weights * 100.0
    assert np.allclose(scaled_1pct, np.round(scaled_1pct), atol=1e-9)
    assert np.allclose(res_sampled.sim_cash_weights.sum(axis=1), 1.0, atol=1e-9)
