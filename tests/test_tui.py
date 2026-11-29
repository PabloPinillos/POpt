"""Async Textual pilot tests for the popt TUI."""

from __future__ import annotations

import asyncio

import numpy as np
import pandas as pd
from textual.containers import ScrollableContainer
from textual.widgets import Checkbox, DataTable, Input, Select, Static

from popt.config import PortfolioConfig
from popt.data import MarketDataset, RiskFreeQuote
from popt.tui import PoptApp


class _FakeTuiProvider:
    def get_eur_prices(
        self,
        tickers: list[str],
        lookback_years: int,
        base_currency: str = "EUR",
        force_refresh: bool = False,
    ) -> MarketDataset:
        dates = pd.date_range("2022-01-01", periods=500, freq="B")
        rng = np.random.default_rng(11)
        data = {
            t: 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.01, size=len(dates)))
            for t in tickers
        }
        df = pd.DataFrame(data, index=dates)
        latest = {t: float(df[t].iloc[-1]) for t in tickers}
        ccy = {t: "EUR" for t in tickers}
        return MarketDataset(prices_eur=df, latest_prices_eur=latest, native_currencies=ccy)

    def get_treasury_risk_free_eur(
        self,
        horizon_years: int,
        lookback_years: int,
        base_currency: str = "EUR",
        force_refresh: bool = False,
    ) -> RiskFreeQuote:
        return RiskFreeQuote(
            horizon_years=horizon_years,
            treasury_ticker="^TNX",
            usd_yield=0.049,
            spot_fx=1.10,
            fx_annual_adjustment=0.003,
            eur_rate=0.0521,
        )


def test_tui_add_holding_and_run_simulation() -> None:
    async def _run() -> None:
        cfg = PortfolioConfig(
            holdings={"VWCE.DE": 5.0, "AAPL": 1.0},
            cash_eur=500.0,
            simulations=80,
        )
        app = PoptApp(config=cfg, provider=_FakeTuiProvider(), autorun=False)
        async with app.run_test(size=(140, 42)) as pilot:
            # Add a 0-share candidate ticker via the TUI inputs
            app.query_one("#input-ticker", Input).value = "GLD"
            app.query_one("#input-shares", Input).value = "0"
            await pilot.click("#btn-add-holding")

            holdings_table = app.query_one("#holdings-table", DataTable)
            assert holdings_table.row_count == 3
            assert "GLD" in app.config_state.holdings

            assert isinstance(app.query_one("#workspace"), ScrollableContainer)
            app.query_one("#input-horizon", Input).value = "10"
            app.query_one("#input-bucket", Input).value = "20"
            assert app.query_one("#check-auto-rf", Checkbox).value is True

            # Trigger simulation via Run button
            await pilot.click("#btn-run")
            for _ in range(40):
                if app.last_result is not None:
                    break
                await asyncio.sleep(0.05)

            assert app.last_result is not None
            assert app.last_result.config.bucket_size_pct == 20.0
            for alloc in app.last_result.candidates["best_ratio"].allocations:
                # 20% of €500.00 = €100.00 per bucket
                buckets = alloc.cash_allocated_eur / 100.0
                assert abs(buckets - round(buckets)) < 1e-6
            assert app.last_result.risk_free_quote is not None
            assert app.query_one("#input-rf", Input).value == "5.21"
            alloc_table = app.query_one("#alloc-table", DataTable)
            assert alloc_table.row_count == 3

            buy_banner_text = str(app.query_one("#buy-banner", Static).content)
            assert "Invest €500.00" in buy_banner_text

            stats_text = str(app.query_one("#candidate-stats", Static).content)
            assert "Current Sharpe:" in stats_text
            assert "Target Sharpe:" in stats_text

            # Switch displayed strategy to Max Sharpe Ratio
            app.query_one("#select-candidate", Select).value = "max_sharpe"
            await pilot.pause()
            assert app.selected_candidate_key == "max_sharpe"
            assert "Max Sharpe Ratio" in str(app.query_one("#buy-banner", Static).content)

    asyncio.run(_run())
