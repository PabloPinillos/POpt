"""Interactive Textual TUI for portfolio input, parameter tuning, and high-res charts."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any
import webbrowser

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.widgets import Button, Checkbox, DataTable, Footer, Header, Input, Label, Select, Static
from textual_plotext import PlotextPlot

from popt.charts import (
    export_matplotlib_png,
    export_plotly_html,
    render_matplotlib_pil,
    render_plotext,
)
from popt.config import VALID_FREQUENCIES, PortfolioConfig, load_config, save_config
from popt.data import MarketDataProvider, YFinanceProvider
from popt.engine import AllocationCandidate, SimulationResult, run_simulation
from popt.metrics import RETURN_METRICS, RISK_METRICS


def _detect_pixel_image_widget_class() -> type | None:
    """Return textual_image's pixel-protocol widget if terminal supports Kitty/Sixel."""
    if not (sys.stdout.isatty() and sys.stdin.isatty()):
        return None
    try:
        import textual_image.widget as tiw

        if issubclass(tiw.Image, (tiw.TGPImage, tiw.SixelImage)):
            return tiw.Image
    except Exception:
        return None
    return None


class PoptApp(App[None]):
    """Interactive TUI for portfolio allocation and risk-return analysis."""

    TITLE = "popt — Portfolio Allocation & CVaR Explorer"
    BINDINGS = [
        Binding("ctrl+r", "run_simulation", "Run", show=True),
        Binding("ctrl+f", "refresh_data", "Refresh Data", show=True),
        Binding("ctrl+o", "open_interactive_chart", "Browser Chart", show=True),
        Binding("ctrl+e", "export_png", "Export PNG", show=True),
        Binding("ctrl+s", "save_config", "Save Config", show=True),
        Binding("q", "quit", "Quit", show=True),
    ]

    CSS = """
    Screen {
        layout: vertical;
    }

    #main-split {
        height: 1fr;
    }

    #sidebar {
        width: 44;
        min-width: 36;
        border-right: solid $primary;
        padding: 0 1;
    }

    #sidebar-scroll {
        height: 1fr;
    }

    #workspace {
        width: 1fr;
        padding: 0 1;
    }

    .section-title {
        text-style: bold;
        color: $accent;
        margin-top: 1;
        margin-bottom: 0;
    }

    .row {
        height: auto;
        margin-bottom: 0;
        align-vertical: middle;
    }

    .field-label {
        width: 15;
        color: $text-muted;
    }

    .field-input {
        width: 1fr;
        height: 1;
        border: none;
        padding: 0 1;
        margin-bottom: 1;
    }

    Select.field-input {
        height: auto;
        border: none;
        padding: 0;
        margin-bottom: 0;
    }

    #holding-add-row {
        height: auto;
        margin-top: 0;
    }

    #input-ticker {
        width: 14;
        height: 1;
        border: none;
        padding: 0 1;
    }

    #input-shares {
        width: 12;
        height: 1;
        border: none;
        padding: 0 1;
        margin-left: 1;
    }

    #btn-add-holding {
        min-width: 7;
        height: 1;
        border: none;
        margin-left: 1;
    }

    #holdings-table {
        height: 7;
        margin-top: 1;
        border: solid $surface-lighten-2;
    }

    #holding-actions {
        height: auto;
        margin-top: 0;
    }

    #action-buttons {
        height: auto;
        padding-top: 1;
        border-top: solid $surface-lighten-2;
    }

    #action-buttons Button {
        margin-right: 1;
        min-width: 8;
    }

    #config-row {
        height: auto;
        margin-top: 0;
    }

    #input-config-path {
        width: 1fr;
        height: 1;
        border: none;
        padding: 0 1;
        margin-bottom: 1;
    }

    #status-bar {
        height: auto;
        padding: 0 1;
        border: solid $surface-lighten-2;
        background: $surface;
        margin-top: 1;
    }

    #buy-banner {
        height: auto;
        padding: 0 1;
        background: $primary-darken-3;
        color: $text;
        text-style: bold;
        margin-top: 0;
    }

    #candidate-bar {
        height: auto;
        margin-top: 1;
        align-vertical: middle;
    }

    #candidate-label {
        width: 15;
        padding-top: 1;
        text-style: bold;
    }

    #select-candidate {
        width: 30;
    }

    #candidate-stats {
        width: 1fr;
        padding-top: 1;
        padding-left: 2;
        color: $text;
    }

    #alloc-table {
        height: auto;
        max-height: 12;
        min-height: 6;
        border: solid $accent-darken-1;
        margin-top: 0;
    }

    #chart-container {
        height: 24;
        min-height: 18;
        border: solid $primary-darken-1;
        margin-top: 1;
        margin-bottom: 1;
    }

    #check-auto-rf {
        height: auto;
        border: none;
        padding: 0;
        margin-bottom: 1;
    }

    #chart-box, #chart-image {
        width: 1fr;
        height: 1fr;
    }
    """

    def __init__(
        self,
        config: PortfolioConfig | None = None,
        config_path: str | Path = "portfolio.toml",
        provider: MarketDataProvider | None = None,
        autorun: bool = True,
        use_pixel_graphics: bool | None = None,
    ) -> None:
        super().__init__()
        self.config_state = (config or PortfolioConfig()).normalized()
        self.config_path = str(config_path)
        self.provider: MarketDataProvider = provider or YFinanceProvider()
        self.autorun = autorun
        self.last_result: SimulationResult | None = None
        self.selected_candidate_key: str = "best_ratio"
        self._is_running = False

        if use_pixel_graphics is False:
            self._pixel_widget_cls: type | None = None
        else:
            self._pixel_widget_cls = _detect_pixel_image_widget_class()

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main-split"):
            with Vertical(id="sidebar"):
                with ScrollableContainer(id="sidebar-scroll"):
                    yield Label("Holdings (0 shares = candidate)", classes="section-title")
                    with Horizontal(id="holding-add-row"):
                        yield Input(placeholder="Ticker", id="input-ticker")
                        yield Input(placeholder="Shares", id="input-shares")
                        yield Button("Set", id="btn-add-holding", variant="primary")
                    yield DataTable(id="holdings-table", cursor_type="row")
                    with Horizontal(id="holding-actions"):
                        yield Button("Remove Selected", id="btn-remove-holding", variant="warning")

                    yield Label("Simulation Parameters", classes="section-title")
                    with Horizontal(classes="row"):
                        yield Label("Cash (EUR):", classes="field-label")
                        yield Input(str(self.config_state.cash_eur), id="input-cash", classes="field-input")
                    with Horizontal(classes="row"):
                        yield Label("Lookback (yrs):", classes="field-label")
                        yield Input(
                            str(self.config_state.lookback_years),
                            id="input-years",
                            classes="field-input",
                        )
                    with Horizontal(classes="row"):
                        yield Label("Horizon (yrs):", classes="field-label")
                        yield Input(
                            str(self.config_state.horizon_years),
                            id="input-horizon",
                            classes="field-input",
                        )
                    with Horizontal(classes="row"):
                        yield Label("Multiple (€):", classes="field-label")
                        yield Input(
                            f"{self.config_state.multiple_eur:g}",
                            placeholder="0 = continuous (e.g. 100)",
                            id="input-multiple",
                            classes="field-input",
                        )
                    with Horizontal(classes="row"):
                        yield Label("Frequency:", classes="field-label")
                        yield Select(
                            [(freq.capitalize(), freq) for freq in VALID_FREQUENCIES],
                            value=self.config_state.frequency,
                            allow_blank=False,
                            id="select-freq",
                            classes="field-input",
                        )
                    with Horizontal(classes="row"):
                        yield Label("Risk Fn:", classes="field-label")
                        yield Select(
                            [(m.label, m.name) for m in RISK_METRICS.values()],
                            value=self.config_state.risk_metric,
                            allow_blank=False,
                            id="select-risk",
                            classes="field-input",
                        )
                    with Horizontal(classes="row"):
                        yield Label("Return Fn:", classes="field-label")
                        yield Select(
                            [(m.label, m.name) for m in RETURN_METRICS.values()],
                            value=self.config_state.return_metric,
                            allow_blank=False,
                            id="select-return",
                            classes="field-input",
                        )
                    with Horizontal(classes="row"):
                        yield Label("CVaR Alpha:", classes="field-label")
                        yield Input(
                            str(self.config_state.cvar_confidence),
                            id="input-alpha",
                            classes="field-input",
                        )
                    yield Checkbox(
                        "Auto UST -> EUR Risk-Free",
                        value=self.config_state.auto_risk_free,
                        id="check-auto-rf",
                    )
                    with Horizontal(classes="row"):
                        yield Label("Risk-Free (%):", classes="field-label")
                        yield Input(
                            f"{self.config_state.risk_free_rate * 100.0:.2f}",
                            id="input-rf",
                            classes="field-input",
                        )
                    with Horizontal(classes="row"):
                        yield Label("Benchmark:", classes="field-label")
                        yield Input(
                            self.config_state.benchmark_ticker,
                            id="input-benchmark",
                            classes="field-input",
                        )
                    with Horizontal(classes="row"):
                        yield Label("Simulations:", classes="field-label")
                        yield Input(
                            str(self.config_state.simulations),
                            id="input-sims",
                            classes="field-input",
                        )

                    yield Label("Config File (TOML/YAML)", classes="section-title")
                    yield Input(self.config_path, id="input-config-path")
                    with Horizontal(id="config-row"):
                        yield Button("Load", id="btn-load", variant="default")
                        yield Button("Save", id="btn-save", variant="default")

                with Horizontal(id="action-buttons"):
                    yield Button("Run", id="btn-run", variant="success")
                    yield Button("Refresh", id="btn-refresh", variant="default")
                    yield Button("Web Plot", id="btn-web", variant="primary")
                    yield Button("PNG", id="btn-export", variant="default")

            with ScrollableContainer(id="workspace"):
                yield Static(
                    "Ready. Edit holdings/parameters on the left and press Run (Ctrl+R).",
                    id="status-bar",
                )
                yield Static(
                    "Extra Cash Buy Plan will appear here after running simulation.",
                    id="buy-banner",
                )
                with Horizontal(id="candidate-bar"):
                    yield Label("View Strategy:", id="candidate-label")
                    yield Select(
                        [
                            ("Best Risk-Adjusted", "best_ratio"),
                            ("Max Sharpe Ratio", "max_sharpe"),
                            ("Minimum Risk", "min_risk"),
                            ("Maximum Return", "max_return"),
                        ],
                        value="best_ratio",
                        allow_blank=False,
                        id="select-candidate",
                    )
                    yield Static("", id="candidate-stats")
                yield DataTable(id="alloc-table", cursor_type="row")
                with Vertical(id="chart-container"):
                    if self._pixel_widget_cls is not None:
                        yield self._pixel_widget_cls(id="chart-image")
                    else:
                        yield PlotextPlot(id="chart-box")
        yield Footer()

    def on_mount(self) -> None:
        holdings_table = self.query_one("#holdings-table", DataTable)
        holdings_table.add_columns("Ticker", "Shares", "Price (€)", "Value (€)")

        alloc_table = self.query_one("#alloc-table", DataTable)
        alloc_table.add_columns(
            "Ticker",
            "Invest (€)",
            "Buy Sh",
            "Cur %",
            "New %",
            "Price (€)",
            "Cur Sh",
            "New Sh",
            "Cur V(€)",
            "New V(€)",
            "Cur CVaR c",
            "New CVaR c",
        )

        self._refresh_holdings_table()
        if self.autorun:
            self.action_run_simulation()

    def _set_status(self, message: str) -> None:
        self.query_one("#status-bar", Static).update(message)

    def _refresh_holdings_table(self) -> None:
        table = self.query_one("#holdings-table", DataTable)
        table.clear()

        price_lookup: dict[str, float] = {}
        if self.last_result is not None:
            for alloc in self.last_result.candidates["best_ratio"].allocations:
                price_lookup[alloc.ticker] = alloc.latest_price_eur

        for ticker, shares in self.config_state.holdings.items():
            price = price_lookup.get(ticker)
            if price is not None:
                val = shares * price
                table.add_row(ticker, f"{shares:.4f}", f"{price:,.2f}", f"{val:,.2f}", key=ticker)
            else:
                table.add_row(ticker, f"{shares:.4f}", "-", "-", key=ticker)

    def _sync_inputs_from_config(self) -> None:
        cfg = self.config_state
        self.query_one("#input-cash", Input).value = str(cfg.cash_eur)
        self.query_one("#input-years", Input).value = str(cfg.lookback_years)
        self.query_one("#input-horizon", Input).value = str(cfg.horizon_years)
        self.query_one("#input-multiple", Input).value = f"{cfg.multiple_eur:g}"
        self.query_one("#check-auto-rf", Checkbox).value = cfg.auto_risk_free
        self.query_one("#select-freq", Select).value = cfg.frequency
        self.query_one("#select-risk", Select).value = cfg.risk_metric
        self.query_one("#select-return", Select).value = cfg.return_metric
        self.query_one("#input-alpha", Input).value = str(cfg.cvar_confidence)
        self.query_one("#input-rf", Input).value = f"{cfg.risk_free_rate * 100.0:.2f}"
        self.query_one("#input-benchmark", Input).value = cfg.benchmark_ticker
        self.query_one("#input-sims", Input).value = str(cfg.simulations)
        self._refresh_holdings_table()

    def _read_config_from_inputs(self) -> PortfolioConfig:
        cash = float(self.query_one("#input-cash", Input).value.strip())
        years = int(self.query_one("#input-years", Input).value.strip())
        horizon = int(self.query_one("#input-horizon", Input).value.strip())
        raw_multiple = self.query_one("#input-multiple", Input).value.strip()
        multiple = float(raw_multiple) if raw_multiple else 0.0
        auto_rf = self.query_one("#check-auto-rf", Checkbox).value
        freq = self.query_one("#select-freq", Select).value
        risk_fn = self.query_one("#select-risk", Select).value
        ret_fn = self.query_one("#select-return", Select).value
        alpha = float(self.query_one("#input-alpha", Input).value.strip())
        rf_pct = float(self.query_one("#input-rf", Input).value.strip())
        benchmark = self.query_one("#input-benchmark", Input).value.strip()
        sims = int(self.query_one("#input-sims", Input).value.strip())

        return PortfolioConfig(
            holdings=dict(self.config_state.holdings),
            cash_eur=cash,
            base_currency=self.config_state.base_currency,
            lookback_years=years,
            horizon_years=horizon,
            multiple_eur=multiple,
            auto_risk_free=auto_rf,
            frequency=freq,  # type: ignore[arg-type]
            risk_metric=str(risk_fn),
            return_metric=str(ret_fn),
            cvar_confidence=alpha,
            risk_free_rate=rf_pct / 100.0,
            benchmark_ticker=benchmark,
            simulations=sims,
            seed=self.config_state.seed,
        ).normalized()

    @on(Button.Pressed, "#btn-add-holding")
    def handle_add_holding(self) -> None:
        raw_ticker = self.query_one("#input-ticker", Input).value.strip().upper()
        raw_shares = self.query_one("#input-shares", Input).value.strip()
        if not raw_ticker:
            self._set_status("Error: Enter a ticker symbol before adding.")
            return
        try:
            shares = float(raw_shares) if raw_shares else 0.0
            if shares < 0:
                raise ValueError("Shares must be >= 0.")
        except ValueError as exc:
            self._set_status(f"Invalid shares for {raw_ticker}: {exc}")
            return

        self.config_state.holdings[raw_ticker] = shares
        self._refresh_holdings_table()
        self.query_one("#input-ticker", Input).value = ""
        self.query_one("#input-shares", Input).value = ""
        self._set_status(f"Updated holding: {raw_ticker} = {shares:.4f} shares.")

    @on(Button.Pressed, "#btn-remove-holding")
    def handle_remove_holding(self) -> None:
        table = self.query_one("#holdings-table", DataTable)
        if table.row_count == 0 or table.cursor_row is None:
            return
        row_values = table.get_row_at(table.cursor_row)
        ticker = str(row_values[0])
        if ticker in self.config_state.holdings:
            del self.config_state.holdings[ticker]
            self._refresh_holdings_table()
            self._set_status(f"Removed {ticker} from portfolio.")

    @on(DataTable.RowSelected, "#holdings-table")
    def handle_holding_selected(self, event: DataTable.RowSelected) -> None:
        table = self.query_one("#holdings-table", DataTable)
        row_values = table.get_row(event.row_key)
        self.query_one("#input-ticker", Input).value = str(row_values[0])
        self.query_one("#input-shares", Input).value = str(row_values[1])

    @on(Select.Changed, "#select-candidate")
    def handle_candidate_changed(self, event: Select.Changed) -> None:
        if event.value is not Select.BLANK:
            self.selected_candidate_key = str(event.value)
            if self.last_result is not None:
                self._render_result(self.last_result)

    @on(Button.Pressed, "#btn-run")
    def handle_run_btn(self) -> None:
        self.action_run_simulation()

    @on(Button.Pressed, "#btn-refresh")
    def handle_refresh_btn(self) -> None:
        self.action_refresh_data()

    @on(Button.Pressed, "#btn-web")
    def handle_web_btn(self) -> None:
        self.action_open_interactive_chart()

    @on(Button.Pressed, "#btn-save")
    def handle_save_btn(self) -> None:
        self.action_save_config()

    @on(Button.Pressed, "#btn-load")
    def handle_load_btn(self) -> None:
        raw_path = self.query_one("#input-config-path", Input).value.strip()
        if not raw_path:
            self._set_status("Error: Specify a config path to load.")
            return
        try:
            loaded = load_config(raw_path)
        except Exception as exc:
            self._set_status(f"Failed to load {raw_path}: {exc}")
            return
        self.config_state = loaded
        self.config_path = raw_path
        self.last_result = None
        self._sync_inputs_from_config()
        self._set_status(f"Loaded config from {raw_path}. Press Run (Ctrl+R) to simulate.")

    @on(Button.Pressed, "#btn-export")
    def handle_export_btn(self) -> None:
        self.action_export_png()

    def action_save_config(self) -> None:
        raw_path = self.query_one("#input-config-path", Input).value.strip() or self.config_path
        try:
            cfg = self._read_config_from_inputs()
            saved = save_config(cfg, raw_path)
            self.config_state = cfg
            self.config_path = str(saved)
            self._set_status(f"Saved configuration to {saved}.")
        except Exception as exc:
            self._set_status(f"Save failed: {exc}")

    def action_export_png(self) -> None:
        if self.last_result is None:
            self._set_status("Run a simulation first before exporting a PNG chart.")
            return
        out_path = Path("popt_frontier.png")
        try:
            saved = export_matplotlib_png(
                self.last_result,
                out_path,
                selected_candidate=self.selected_candidate_key,
            )
            self._set_status(f"Exported high-res chart to {saved.resolve()}.")
        except Exception as exc:
            self._set_status(f"Export failed: {exc}")

    def action_open_interactive_chart(self) -> None:
        if self.last_result is None:
            self._set_status("Run a simulation first before opening the interactive chart.")
            return
        cache_dir = Path.home() / ".cache" / "popt"
        out_path = cache_dir / "interactive_frontier.html"
        try:
            saved = export_plotly_html(
                self.last_result,
                out_path,
                selected_candidate=self.selected_candidate_key,
            )
            webbrowser.open(saved.as_uri())
            self._set_status(f"Opened interactive Plotly chart: {saved}")
        except Exception as exc:
            self._set_status(f"Failed to open browser chart: {exc}")

    def action_run_simulation(self) -> None:
        self._launch_simulation(force_refresh=False)

    def action_refresh_data(self) -> None:
        self._launch_simulation(force_refresh=True)

    def _launch_simulation(self, force_refresh: bool) -> None:
        if self._is_running:
            self._set_status("Simulation already running...")
            return
        try:
            cfg = self._read_config_from_inputs()
        except Exception as exc:
            self._set_status(f"Invalid parameters: {exc}")
            return

        if not cfg.holdings:
            self._set_status("Add at least one ticker before running simulation.")
            return

        self.config_state = cfg
        self._is_running = True
        verb = "Refreshing market data and running" if force_refresh else "Running"
        self._set_status(f"{verb} {cfg.simulations:,} simulations for {', '.join(cfg.holdings)}...")
        self._run_worker(cfg, force_refresh)

    @work(thread=True)
    def _run_worker(self, cfg: PortfolioConfig, force_refresh: bool) -> None:
        try:
            result = run_simulation(cfg, self.provider, force_refresh=force_refresh)
        except Exception as exc:
            self.call_from_thread(self._on_simulation_error, str(exc))
            return
        self.call_from_thread(self._on_simulation_success, result)

    def _on_simulation_error(self, error_msg: str) -> None:
        self._is_running = False
        self._set_status(f"Error: {error_msg}")

    def _on_simulation_success(self, result: SimulationResult) -> None:
        self._is_running = False
        self.last_result = result
        self.config_state = result.config
        if result.risk_free_quote is not None:
            self.query_one("#input-rf", Input).value = f"{result.config.risk_free_rate * 100.0:.2f}"
        self._refresh_holdings_table()
        self._render_result(result)

    def _render_result(self, result: SimulationResult) -> None:
        cand = result.candidates.get(
            self.selected_candidate_key, result.candidates["best_ratio"]
        )
        self._update_status_summary(result, cand)
        self._update_candidate_table(cand)
        self._render_chart(result)

    def _render_chart(self, result: SimulationResult) -> None:
        if self._pixel_widget_cls is not None:
            container = self.query_one("#chart-container")
            width_px = max(800, container.size.width * 10)
            height_px = max(460, container.size.height * 20)
            pil_img = render_matplotlib_pil(
                result,
                selected_candidate=self.selected_candidate_key,
                width_px=width_px,
                height_px=height_px,
                dark=True,
            )
            img_widget: Any = self.query_one("#chart-image")
            img_widget.image = pil_img
            img_widget.refresh()
        else:
            plot_widget = self.query_one("#chart-box", PlotextPlot)
            render_plotext(
                plot_widget.plt,
                result,
                selected_candidate=self.selected_candidate_key,
            )
            plot_widget.refresh()

    def _update_status_summary(
        self,
        result: SimulationResult,
        cand: AllocationCandidate,
    ) -> None:
        if result.current_portfolio is not None:
            cur_sharpe = (
                f"{result.current_portfolio.sharpe:.3f}"
                if result.current_portfolio.sharpe is not None
                else "n/a"
            )
            cur_part = (
                f"Current: Ret {result.current_portfolio.expected_return * 100:.2f}% | "
                f"Risk {result.current_portfolio.risk * 100:.2f}% | Sharpe {cur_sharpe}"
            )
        else:
            cur_sharpe = "n/a"
            cur_part = "Current: 0.00 EUR"

        bench_sharpe = (
            f"{result.benchmark_portfolio.sharpe:.3f}"
            if result.benchmark_portfolio.sharpe is not None
            else "n/a"
        )
        bench_part = (
            f"{result.benchmark_portfolio.label}: "
            f"Ret {result.benchmark_portfolio.expected_return * 100:.2f}% | "
            f"Risk {result.benchmark_portfolio.risk * 100:.2f}% | Sharpe {bench_sharpe}"
        )
        summary = (
            f"Value: €{result.current_total_eur:,.2f} + €{result.cash_eur:,.2f} "
            f"= €{result.post_total_eur:,.2f}  |  {cur_part}  |  {bench_part}"
        )
        if result.risk_free_quote is not None:
            q = result.risk_free_quote
            summary += (
                f"\nRF ({q.horizon_years}y UST {q.treasury_ticker} {q.usd_yield * 100:.2f}% "
                f"@ Spot EURUSD {q.spot_fx:.4f} -> {q.eur_rate * 100:.2f}% {result.config.base_currency})"
            )
        if self._pixel_widget_cls is None:
            summary += "  |  Tip: Ctrl+O for high-res interactive Web Plot"
        if result.warnings:
            summary += f"\nWarning: {result.warnings[0]}"
        self._set_status(summary)

        # Direct, unmistakable extra-cash buy plan banner
        buys = [a for a in cand.allocations if a.cash_allocated_eur >= 0.01]
        if result.cash_eur <= 0:
            buy_text = "Extra Cash Buy Plan (€0.00): No new cash allocated."
        elif buys:
            buys_sorted = sorted(buys, key=lambda a: a.cash_allocated_eur, reverse=True)
            parts = [
                f"{a.ticker}: €{a.cash_allocated_eur:,.2f} ({a.buy_shares:.4f} sh)"
                for a in buys_sorted
            ]
            buy_text = f"Invest €{result.cash_eur:,.2f} [{cand.title}] -> " + " | ".join(parts)
        else:
            buy_text = f"Invest €{result.cash_eur:,.2f} [{cand.title}]: see allocation table below."
        self.query_one("#buy-banner", Static).update(buy_text)

        target_sharpe = f"{cand.sharpe:.3f}" if cand.sharpe is not None else "n/a"
        ratio_str = f"{cand.ratio:.3f}" if cand.ratio is not None else "n/a"
        self.query_one("#candidate-stats", Static).update(
            f"Current Sharpe: {cur_sharpe}  |  Target Sharpe: {target_sharpe}  |  "
            f"Ret: {cand.expected_return * 100:.2f}% | Risk: {cand.risk * 100:.2f}% | "
            f"Excess/Risk: {ratio_str}"
        )

    def _update_candidate_table(self, cand: AllocationCandidate) -> None:
        table = self.query_one("#alloc-table", DataTable)
        table.clear()
        sorted_allocs = sorted(
            cand.allocations, key=lambda a: a.cash_allocated_eur, reverse=True
        )
        for a in sorted_allocs:
            table.add_row(
                a.ticker,
                f"{a.cash_allocated_eur:,.2f}",
                f"{a.buy_shares:.4f}",
                f"{a.current_weight * 100:.1f}%",
                f"{a.new_weight * 100:.1f}%",
                f"{a.latest_price_eur:,.2f}",
                f"{a.current_shares:.4f}",
                f"{a.new_shares:.4f}",
                f"{a.current_value_eur:,.2f}",
                f"{a.new_value_eur:,.2f}",
                f"{a.current_cvar_contrib * 100:.2f}%",
                f"{a.new_cvar_contrib * 100:.2f}%",
            )


def launch_tui(
    config: PortfolioConfig | None = None,
    config_path: str | Path = "portfolio.toml",
    provider: MarketDataProvider | None = None,
    autorun: bool = True,
) -> None:
    """Launch the interactive Textual TUI."""
    app = PoptApp(
        config=config,
        config_path=config_path,
        provider=provider,
        autorun=autorun,
    )
    app.run()
