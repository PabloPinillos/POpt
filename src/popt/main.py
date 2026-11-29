"""Entrypoint for popt TUI and optional headless simulation export."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from typing import Sequence

from popt.charts import export_matplotlib_png, export_plotly_html
from popt.config import VALID_FREQUENCIES, PortfolioConfig, load_config
from popt.data import YFinanceProvider
from popt.engine import run_simulation
from popt.metrics import RETURN_METRICS, RISK_METRICS
from popt.tui import launch_tui


def _load_metrics_plugin(path_str: str) -> None:
    """Import a user Python file to register custom @register_risk_metric / return metrics."""
    plugin_path = Path(path_str).expanduser().resolve()
    if not plugin_path.exists():
        raise FileNotFoundError(f"Custom metrics file not found: {plugin_path}")
    spec = importlib.util.spec_from_file_location("popt_custom_metrics", plugin_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load metrics module from {plugin_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="popt",
        description="Interactive TUI portfolio allocation tool using CVaR and Monte Carlo.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default=None,
        help="Path to TOML/YAML portfolio config file.",
    )
    parser.add_argument("--cash", type=float, default=None, help="Override cash to allocate (EUR).")
    parser.add_argument("--years", type=int, default=None, help="Override lookback years.")
    parser.add_argument("--horizon", type=int, default=None, help="Override investment horizon (years) for US Treasury RF.")
    parser.add_argument(
        "--multiple",
        type=float,
        default=None,
        help="Multiple of EUR per allocation bucket (e.g. 100, 0 for continuous).",
    )
    parser.add_argument(
        "--freq",
        choices=VALID_FREQUENCIES,
        default=None,
        help="Override historical sampling frequency.",
    )
    parser.add_argument(
        "--risk-fn",
        type=str,
        default=None,
        help=f"Risk metric name (built-in: {', '.join(RISK_METRICS)}).",
    )
    parser.add_argument(
        "--return-fn",
        type=str,
        default=None,
        help=f"Return metric name (built-in: {', '.join(RETURN_METRICS)}).",
    )
    parser.add_argument("--rf", type=float, default=None, help="Risk-free rate as decimal (e.g. 0.025).")
    parser.add_argument("--alpha", type=float, default=None, help="CVaR confidence level (e.g. 0.95).")
    parser.add_argument("--benchmark", type=str, default=None, help="Market benchmark ticker (default ^GSPC).")
    parser.add_argument("--sims", type=int, default=None, help="Number of Monte Carlo simulations.")
    parser.add_argument(
        "--metrics-file",
        type=str,
        default=None,
        help="Optional Python file registering custom risk/return metrics.",
    )
    parser.add_argument(
        "--no-autorun",
        action="store_true",
        help="Open TUI without automatically running simulation on startup.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run simulation without TUI and print allocation summary to stdout.",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="When used with --headless, export chart (.png or interactive .html) to this path.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Bypass local SQLite price cache and re-download historical prices.",
    )
    return parser


def _resolve_config(args: argparse.Namespace) -> tuple[PortfolioConfig, str]:
    config_path = args.config
    if config_path is not None:
        cfg = load_config(config_path)
    elif Path("portfolio.toml").exists():
        config_path = "portfolio.toml"
        cfg = load_config(config_path)
    else:
        config_path = "portfolio.toml"
        cfg = PortfolioConfig()

    if args.cash is not None:
        cfg.cash_eur = args.cash
    if args.years is not None:
        cfg.lookback_years = args.years
    if args.horizon is not None:
        cfg.horizon_years = args.horizon
    if args.multiple is not None:
        cfg.multiple_eur = args.multiple
    if args.freq is not None:
        cfg.frequency = args.freq
    if args.risk_fn is not None:
        cfg.risk_metric = args.risk_fn
    if args.return_fn is not None:
        cfg.return_metric = args.return_fn
    if args.rf is not None:
        cfg.risk_free_rate = args.rf
        cfg.auto_risk_free = False
    if args.alpha is not None:
        cfg.cvar_confidence = args.alpha
    if args.benchmark is not None:
        cfg.benchmark_ticker = args.benchmark
    if args.sims is not None:
        cfg.simulations = args.sims

    return cfg.normalized(), config_path


def _print_headless_summary(result) -> None:
    print(
        f"Portfolio: {result.current_total_eur:,.2f} EUR + {result.cash_eur:,.2f} EUR "
        f"= {result.post_total_eur:,.2f} EUR"
    )
    if result.risk_free_quote is not None:
        q = result.risk_free_quote
        print(
            f"Risk-Free ({q.horizon_years}y UST {q.treasury_ticker}): "
            f"{q.usd_yield * 100:.2f}% USD | Spot EURUSD {q.spot_fx:.4f} -> "
            f"{q.eur_rate * 100:.2f}% {result.config.base_currency}"
        )
    bench_s = (
        f"{result.benchmark_portfolio.sharpe:.3f}"
        if result.benchmark_portfolio.sharpe is not None
        else "n/a"
    )
    print(
        f"Benchmark ({result.benchmark_portfolio.label}): "
        f"Ret={result.benchmark_portfolio.expected_return * 100:.2f}%, "
        f"Risk={result.benchmark_portfolio.risk * 100:.2f}%, Sharpe={bench_s}"
    )
    if result.current_portfolio is not None:
        cur_s = (
            f"{result.current_portfolio.sharpe:.3f}"
            if result.current_portfolio.sharpe is not None
            else "n/a"
        )
        print(
            f"Current Portfolio: "
            f"Ret={result.current_portfolio.expected_return * 100:.2f}%, "
            f"Risk={result.current_portfolio.risk * 100:.2f}%, Sharpe={cur_s}"
        )

    for key in ("best_ratio", "max_sharpe"):
        cand = result.candidates[key]
        ratio_str = f"{cand.ratio:.3f}" if cand.ratio is not None else "n/a"
        sharpe_str = f"{cand.sharpe:.3f}" if cand.sharpe is not None else "n/a"
        print(
            f"\n{cand.title}: "
            f"Ret={cand.expected_return * 100:.2f}%, Risk={cand.risk * 100:.2f}%, "
            f"Sharpe={sharpe_str}, Excess/Risk={ratio_str}"
        )
        for a in sorted(cand.allocations, key=lambda x: x.cash_allocated_eur, reverse=True):
            print(
                f"  {a.ticker:<10} buy {a.cash_allocated_eur:>8.2f} EUR "
                f"({a.buy_shares:>7.4f} sh @ {a.latest_price_eur:>7.2f} EUR) "
                f"| weight {a.current_weight * 100:5.1f}% -> {a.new_weight * 100:5.1f}% "
                f"| CVaR {a.current_cvar_contrib * 100:5.2f}% -> {a.new_cvar_contrib * 100:5.2f}%"
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.metrics_file:
        _load_metrics_plugin(args.metrics_file)

    cfg, config_path = _resolve_config(args)
    provider = YFinanceProvider()

    if args.headless:
        result = run_simulation(cfg, provider, force_refresh=args.refresh)
        _print_headless_summary(result)
        if args.save:
            if args.save.lower().endswith(".html"):
                out = export_plotly_html(result, args.save)
            else:
                out = export_matplotlib_png(result, args.save)
            print(f"\nSaved chart to {out}")
        return 0

    launch_tui(
        config=cfg,
        config_path=config_path,
        provider=provider,
        autorun=not args.no_autorun,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
