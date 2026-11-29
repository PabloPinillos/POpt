"""High-resolution Matplotlib, interactive Plotly, and Braille plotext chart renderers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np

from popt.engine import SimulationResult


def render_plotext(
    plt: Any,
    result: SimulationResult,
    selected_candidate: str = "best_ratio",
) -> None:
    """Populate a plotext (or textual_plotext.Plot) canvas using high-res Braille dots."""
    plt.clear_data()

    sim_x = result.sim_risks * 100.0
    sim_y = result.sim_returns * 100.0

    if len(sim_x) > 1500:
        step = max(1, len(sim_x) // 1500)
        cloud_x = sim_x[::step].tolist()
        cloud_y = sim_y[::step].tolist()
    else:
        cloud_x = sim_x.tolist()
        cloud_y = sim_y.tolist()

    if cloud_x:
        plt.scatter(cloud_x, cloud_y, marker="braille", color="cyan", label="Monte Carlo")

    rf_x = 0.0
    rf_y = result.risk_free_point.expected_return * 100.0
    bench_x = result.benchmark_portfolio.risk * 100.0
    bench_y = result.benchmark_portfolio.expected_return * 100.0

    all_x = list(sim_x) + [rf_x, bench_x]
    all_y = list(sim_y) + [rf_y, bench_y]

    if result.current_portfolio is not None:
        cur_x = result.current_portfolio.risk * 100.0
        cur_y = result.current_portfolio.expected_return * 100.0
        all_x.append(cur_x)
        all_y.append(cur_y)
    else:
        cur_x = cur_y = None

    anchor_key = "max_sharpe" if selected_candidate == "max_sharpe" else "best_ratio"
    anchor = result.candidates.get(anchor_key) or result.candidates.get("best_ratio")
    if anchor is not None and anchor.risk > 1e-6:
        anc_x = anchor.risk * 100.0
        anc_y = anchor.expected_return * 100.0
        max_plot_x = max(max(all_x), anc_x) * 1.05
        slope = (anc_y - rf_y) / anc_x
        plt.plot([rf_x, max_plot_x], [rf_y, rf_y + slope * max_plot_x], color="white", label="CAL")

    plt.scatter([rf_x], [rf_y], marker="sd", color="green", label=f"Risk-Free ({rf_y:.1f}%)")
    plt.scatter([bench_x], [bench_y], marker="sd", color="magenta", label=result.benchmark_portfolio.label)

    if cur_x is not None and cur_y is not None:
        plt.scatter([cur_x], [cur_y], marker="sd", color="yellow", label="Current")

    sel = result.candidates.get(selected_candidate) or anchor
    if sel is not None:
        plt.scatter(
            [sel.risk * 100.0],
            [sel.expected_return * 100.0],
            marker="sd",
            color="red",
            label=f"Target ({sel.title})",
        )

    min_x = min(0.0, min(all_x))
    max_x = max(all_x)
    pad_x = max(1.0, (max_x - min_x) * 0.08)
    min_y = min(all_y)
    max_y = max(all_y)
    pad_y = max(1.0, (max_y - min_y) * 0.12)

    plt.xlim(min_x - pad_x * 0.3, max_x + pad_x)
    plt.ylim(min_y - pad_y, max_y + pad_y)
    plt.grid(True, True)
    plt.title(
        f"Risk vs Return ({result.config.lookback_years}y {result.config.frequency}, "
        f"+{result.cash_eur:,.0f} {result.config.base_currency})"
    )
    plt.xlabel(f"{result.risk_metric_label} (%)")
    plt.ylabel(f"{result.return_metric_label} (%)")


def _build_matplotlib_figure(
    result: SimulationResult,
    selected_candidate: str = "best_ratio",
    dark: bool = False,
    figsize: tuple[float, float] = (10.0, 6.2),
    dpi: int = 160,
):
    """Build a crisp Matplotlib figure shared by TUI image rendering and PNG export."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt_mpl

    bg_color = "#131722" if dark else "#ffffff"
    panel_color = "#1b2130" if dark else "#f9fafc"
    fg_color = "#e6edf3" if dark else "#1f2328"
    grid_color = "#2d3648" if dark else "#d8dee4"
    cal_color = "#8b949e" if dark else "#444444"
    edge_color = "#ffffff" if dark else "#111111"

    fig, ax = plt_mpl.subplots(figsize=figsize, dpi=dpi, facecolor=bg_color)
    ax.set_facecolor(panel_color)

    sim_x = result.sim_risks * 100.0
    sim_y = result.sim_returns * 100.0
    rf_y = result.risk_free_point.expected_return * 100.0

    # Color scatter points by Sharpe ratio when finite, otherwise fallback to 0
    color_vals = np.where(np.isfinite(result.sim_sharpes), result.sim_sharpes, 0.0)

    sc = ax.scatter(
        sim_x,
        sim_y,
        c=color_vals,
        cmap="turbo" if dark else "viridis",
        alpha=0.68,
        s=18,
        edgecolors="none",
        label="Monte Carlo Allocations",
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Sharpe Ratio", color=fg_color)
    cbar.ax.yaxis.set_tick_params(color=fg_color)
    plt_mpl.setp(cbar.ax.yaxis.get_ticklabels(), color=fg_color)

    anchor_key = "max_sharpe" if selected_candidate == "max_sharpe" else "best_ratio"
    anchor = result.candidates.get(anchor_key) or result.candidates.get("best_ratio")
    if anchor is not None and anchor.risk > 1e-6:
        anc_x = anchor.risk * 100.0
        anc_y = anchor.expected_return * 100.0
        max_x = max(float(sim_x.max()), result.benchmark_portfolio.risk * 100.0, anc_x) * 1.08
        slope = (anc_y - rf_y) / anc_x
        ax.plot(
            [0.0, max_x],
            [rf_y, rf_y + slope * max_x],
            linestyle="--",
            color=cal_color,
            linewidth=1.4,
            label="Capital Allocation Line",
        )

    ax.scatter(
        [0.0],
        [rf_y],
        color="#2ea043",
        marker="D",
        s=95,
        edgecolor=edge_color,
        linewidth=0.8,
        zorder=5,
        label=f"Risk-Free ({rf_y:.2f}%)",
    )

    bench_sharpe = (
        f" (Sharpe {result.benchmark_portfolio.sharpe:.2f})"
        if result.benchmark_portfolio.sharpe is not None
        else ""
    )
    ax.scatter(
        [result.benchmark_portfolio.risk * 100.0],
        [result.benchmark_portfolio.expected_return * 100.0],
        color="#a371f7",
        marker="^",
        s=130,
        edgecolor=edge_color,
        linewidth=0.8,
        zorder=5,
        label=f"{result.benchmark_portfolio.label}{bench_sharpe}",
    )

    if result.current_portfolio is not None:
        cur_sharpe = (
            f" (Sharpe {result.current_portfolio.sharpe:.2f})"
            if result.current_portfolio.sharpe is not None
            else ""
        )
        ax.scatter(
            [result.current_portfolio.risk * 100.0],
            [result.current_portfolio.expected_return * 100.0],
            color="#f0883e",
            marker="o",
            s=135,
            edgecolor=edge_color,
            linewidth=1.0,
            zorder=6,
            label=f"Current Portfolio{cur_sharpe}",
        )

    candidate_styles = {
        "best_ratio": ("#ff5555", "*"),
        "max_sharpe": ("#ffd700", "P"),
        "min_risk": ("#58a6ff", "s"),
        "max_return": ("#39c5cf", "v"),
    }
    for key, cand in result.candidates.items():
        color, marker = candidate_styles.get(key, ("#ff5555", "*"))
        is_sel = key == selected_candidate
        size = 240 if is_sel else 115
        sharpe_txt = f" (Sharpe {cand.sharpe:.2f})" if cand.sharpe is not None else ""
        prefix = "★ " if is_sel else ""
        ax.scatter(
            [cand.risk * 100.0],
            [cand.expected_return * 100.0],
            color=color,
            marker=marker,
            s=size,
            edgecolor=edge_color,
            linewidth=1.1 if is_sel else 0.7,
            zorder=8 if is_sel else 7,
            label=f"{prefix}{cand.title}{sharpe_txt}",
        )

    ax.axhline(rf_y, color="#2ea043", linestyle=":", alpha=0.45)
    ax.axvline(0.0, color=cal_color, linestyle=":", alpha=0.45)
    ax.grid(True, linestyle="--", color=grid_color, alpha=0.6)
    ax.tick_params(colors=fg_color)
    for spine in ax.spines.values():
        spine.set_color(grid_color)

    ax.set_xlabel(f"{result.risk_metric_label} (%)", color=fg_color)
    ax.set_ylabel(f"{result.return_metric_label} (%)", color=fg_color)
    ax.set_title(
        f"Portfolio Allocation Frontier ({result.config.lookback_years}y {result.config.frequency}, "
        f"+{result.cash_eur:,.0f} {result.config.base_currency})",
        color=fg_color,
        fontweight="bold",
        pad=10,
    )
    leg = ax.legend(
        loc="best",
        fontsize=8.0,
        frameon=True,
        facecolor=bg_color,
        edgecolor=grid_color,
    )
    for text in leg.get_texts():
        text.set_color(fg_color)

    fig.tight_layout()
    return fig


def render_matplotlib_pil(
    result: SimulationResult,
    selected_candidate: str = "best_ratio",
    width_px: int = 1100,
    height_px: int = 640,
    dark: bool = True,
):
    """Render high-precision Matplotlib scatter plot to an in-memory PIL Image."""
    import matplotlib.pyplot as plt_mpl
    from PIL import Image as PILImage

    dpi = 140
    figsize = (max(6.0, width_px / dpi), max(3.8, height_px / dpi))
    fig = _build_matplotlib_figure(
        result,
        selected_candidate=selected_candidate,
        dark=dark,
        figsize=figsize,
        dpi=dpi,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    plt_mpl.close(fig)
    buf.seek(0)
    return PILImage.open(buf)


def export_matplotlib_png(
    result: SimulationResult,
    output_path: str | Path,
    selected_candidate: str = "best_ratio",
) -> Path:
    """Export a high-resolution risk-return scatter plot to PNG using Matplotlib."""
    import matplotlib.pyplot as plt_mpl

    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = _build_matplotlib_figure(
        result,
        selected_candidate=selected_candidate,
        dark=False,
        figsize=(10.5, 6.5),
        dpi=180,
    )
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt_mpl.close(fig)
    return out


def export_plotly_html(
    result: SimulationResult,
    output_path: str | Path,
    selected_candidate: str = "best_ratio",
) -> Path:
    """Generate an interactive zoomable/hoverable Plotly HTML risk-return chart."""
    import plotly.graph_objects as go

    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)

    sim_x = result.sim_risks * 100.0
    sim_y = result.sim_returns * 100.0
    sharpes = np.where(np.isfinite(result.sim_sharpes), result.sim_sharpes, 0.0)

    hover_texts: list[str] = []
    for i in range(len(sim_x)):
        parts = [
            f"<b>{t}</b>: €{result.sim_cash_weights[i, j] * result.cash_eur:,.0f} "
            f"({result.sim_post_weights[i, j] * 100:.1f}%)"
            for j, t in enumerate(result.tickers)
        ]
        hover_texts.append(
            f"Return: {sim_y[i]:.2f}%<br>"
            f"Risk: {sim_x[i]:.2f}%<br>"
            f"Sharpe: {sharpes[i]:.3f}<br>" + "<br>".join(parts)
        )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sim_x,
            y=sim_y,
            mode="markers",
            name="Monte Carlo Allocations",
            text=hover_texts,
            hoverinfo="text",
            marker=dict(
                size=6,
                opacity=0.72,
                color=sharpes,
                colorscale="Viridis",
                colorbar=dict(title="Sharpe"),
            ),
        )
    )

    rf_y = result.risk_free_point.expected_return * 100.0
    anchor_key = "max_sharpe" if selected_candidate == "max_sharpe" else "best_ratio"
    anchor = result.candidates.get(anchor_key) or result.candidates.get("best_ratio")
    if anchor is not None and anchor.risk > 1e-6:
        anc_x = anchor.risk * 100.0
        anc_y = anchor.expected_return * 100.0
        max_x = max(float(sim_x.max()), result.benchmark_portfolio.risk * 100.0, anc_x) * 1.08
        slope = (anc_y - rf_y) / anc_x
        fig.add_trace(
            go.Scatter(
                x=[0.0, max_x],
                y=[rf_y, rf_y + slope * max_x],
                mode="lines",
                name="Capital Allocation Line",
                line=dict(dash="dash", color="#8b949e", width=1.8),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[rf_y],
            mode="markers",
            name=f"Risk-Free ({rf_y:.2f}%)",
            marker=dict(symbol="diamond", size=12, color="#2ea043"),
        )
    )

    bench_sharpe = (
        f" | Sharpe: {result.benchmark_portfolio.sharpe:.3f}"
        if result.benchmark_portfolio.sharpe is not None
        else ""
    )
    fig.add_trace(
        go.Scatter(
            x=[result.benchmark_portfolio.risk * 100.0],
            y=[result.benchmark_portfolio.expected_return * 100.0],
            mode="markers",
            name=result.benchmark_portfolio.label,
            text=[
                f"<b>{result.benchmark_portfolio.label}</b><br>"
                f"Return: {result.benchmark_portfolio.expected_return * 100:.2f}%<br>"
                f"Risk: {result.benchmark_portfolio.risk * 100:.2f}%{bench_sharpe}"
            ],
            hoverinfo="text",
            marker=dict(symbol="triangle-up", size=14, color="#a371f7"),
        )
    )

    if result.current_portfolio is not None:
        cur_sharpe = (
            f"<br>Sharpe: {result.current_portfolio.sharpe:.3f}"
            if result.current_portfolio.sharpe is not None
            else ""
        )
        fig.add_trace(
            go.Scatter(
                x=[result.current_portfolio.risk * 100.0],
                y=[result.current_portfolio.expected_return * 100.0],
                mode="markers",
                name="Current Portfolio",
                text=[
                    f"<b>Current Portfolio</b><br>"
                    f"Return: {result.current_portfolio.expected_return * 100:.2f}%<br>"
                    f"Risk: {result.current_portfolio.risk * 100:.2f}%{cur_sharpe}"
                ],
                hoverinfo="text",
                marker=dict(symbol="circle", size=14, color="#f0883e", line=dict(width=1.5, color="black")),
            )
        )

    cand_styles = {
        "best_ratio": ("star", "#ff5555"),
        "max_sharpe": ("cross", "#ffd700"),
        "min_risk": ("square", "#58a6ff"),
        "max_return": ("triangle-down", "#39c5cf"),
    }
    for key, cand in result.candidates.items():
        symbol, color = cand_styles.get(key, ("star", "#ff5555"))
        is_sel = key == selected_candidate
        sharpe_line = f"<br>Sharpe: {cand.sharpe:.3f}" if cand.sharpe is not None else ""
        alloc_lines = "<br>".join(
            f"<b>{a.ticker}</b>: Buy €{a.cash_allocated_eur:,.2f} ({a.buy_shares:.4f} sh) -> {a.new_weight * 100:.1f}%"
            for a in cand.allocations
        )
        fig.add_trace(
            go.Scatter(
                x=[cand.risk * 100.0],
                y=[cand.expected_return * 100.0],
                mode="markers",
                name=f"{'★ ' if is_sel else ''}{cand.title}",
                text=[
                    f"<b>{cand.title}</b><br>"
                    f"Return: {cand.expected_return * 100:.2f}%<br>"
                    f"Risk: {cand.risk * 100:.2f}%{sharpe_line}<br><br>{alloc_lines}"
                ],
                hoverinfo="text",
                marker=dict(
                    symbol=symbol,
                    size=18 if is_sel else 13,
                    color=color,
                    line=dict(width=1.5, color="black"),
                ),
            )
        )

    fig.update_layout(
        title=(
            f"Portfolio Allocation Frontier ({result.config.lookback_years}y "
            f"{result.config.frequency}, +{result.cash_eur:,.2f} {result.config.base_currency})"
        ),
        xaxis_title=f"{result.risk_metric_label} (%)",
        yaxis_title=f"{result.return_metric_label} (%)",
        template="plotly_dark",
        hovermode="closest",
        height=720,
    )
    fig.write_html(str(out), include_plotlyjs="cdn")
    return out
