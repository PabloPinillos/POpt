"""Extensible registry of portfolio risk and expected return metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass(frozen=True)
class MetricContext:
    """Precomputed historical return statistics passed to risk and return metrics."""

    returns: np.ndarray  # shape (T, N_assets) period simple returns
    periods_per_year: int
    mean_period: np.ndarray  # shape (N_assets,)
    mean_annual: np.ndarray  # shape (N_assets,)
    cov_period: np.ndarray  # shape (N_assets, N_assets)
    cov_annual: np.ndarray  # shape (N_assets, N_assets)
    confidence: float = 0.95
    risk_free_rate: float = 0.025
    market_returns: np.ndarray | None = None  # shape (T,) aligned market period returns
    market_mean_annual: float | None = None
    betas: np.ndarray | None = None  # shape (N_assets,) OLS betas vs market
    capm_expected_annual: np.ndarray | None = None  # shape (N_assets,) R_f + β (E[R_m]-R_f)

    @classmethod
    def from_returns(
        cls,
        returns_df: pd.DataFrame,
        periods_per_year: int,
        confidence: float = 0.95,
        risk_free_rate: float = 0.025,
        market_returns: np.ndarray | pd.Series | None = None,
    ) -> MetricContext:
        """Build MetricContext from an aligned DataFrame of period returns.

        When ``market_returns`` is provided (same length as ``returns_df``), also
        precomputes OLS betas and CAPM expected returns vs that market series.
        """
        arr = returns_df.to_numpy(dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError("Need at least 2 return observations to compute portfolio metrics.")
        mean_p = arr.mean(axis=0)
        cov_p = np.atleast_2d(np.cov(arr, rowvar=False, ddof=1))

        mkt_arr: np.ndarray | None = None
        market_mean_annual: float | None = None
        betas: np.ndarray | None = None
        capm_expected_annual: np.ndarray | None = None
        if market_returns is not None:
            mkt_arr = np.asarray(market_returns, dtype=float).reshape(-1)
            if mkt_arr.shape[0] != arr.shape[0]:
                raise ValueError(
                    f"market_returns length {mkt_arr.shape[0]} does not match "
                    f"asset returns length {arr.shape[0]}."
                )
            var_m = float(np.var(mkt_arr, ddof=1))
            mkt_demean = mkt_arr - mkt_arr.mean()
            asset_demean = arr - mean_p
            # Cov(r_i, r_m) = E[(r_i-μ_i)(r_m-μ_m)] with sample ddof=1
            cov_im = (asset_demean * mkt_demean[:, None]).sum(axis=0) / (arr.shape[0] - 1)
            if var_m <= 1e-18:
                betas = np.zeros(arr.shape[1], dtype=float)
            else:
                betas = cov_im / var_m
            market_mean_annual = float(mkt_arr.mean() * periods_per_year)
            capm_expected_annual = risk_free_rate + betas * (market_mean_annual - risk_free_rate)

        return cls(
            returns=arr,
            periods_per_year=periods_per_year,
            mean_period=mean_p,
            mean_annual=mean_p * periods_per_year,
            cov_period=cov_p,
            cov_annual=cov_p * periods_per_year,
            confidence=confidence,
            risk_free_rate=risk_free_rate,
            market_returns=mkt_arr,
            market_mean_annual=market_mean_annual,
            betas=betas,
            capm_expected_annual=capm_expected_annual,
        )


RiskFn = Callable[[np.ndarray, MetricContext], np.ndarray]
ReturnFn = Callable[[np.ndarray, MetricContext], np.ndarray]


@dataclass(frozen=True)
class RegisteredMetric:
    """Metadata and callable for a registered risk or return metric."""

    name: str
    label: str
    description: str
    fn: Callable[[np.ndarray, MetricContext], np.ndarray]


RISK_METRICS: dict[str, RegisteredMetric] = {}
RETURN_METRICS: dict[str, RegisteredMetric] = {}


def register_risk_metric(
    name: str,
    label: str,
    description: str,
) -> Callable[[RiskFn], RiskFn]:
    """Decorator to register a vectorized risk function (weights (M, N) -> risk (M,))."""

    def decorator(fn: RiskFn) -> RiskFn:
        RISK_METRICS[name] = RegisteredMetric(
            name=name,
            label=label,
            description=description,
            fn=fn,
        )
        return fn

    return decorator


def register_return_metric(
    name: str,
    label: str,
    description: str,
) -> Callable[[ReturnFn], ReturnFn]:
    """Decorator to register a vectorized return function (weights (M, N) -> return (M,))."""

    def decorator(fn: ReturnFn) -> ReturnFn:
        RETURN_METRICS[name] = RegisteredMetric(
            name=name,
            label=label,
            description=description,
            fn=fn,
        )
        return fn

    return decorator


def get_risk_metric(name: str) -> RegisteredMetric:
    """Look up a registered risk metric by name."""
    if name not in RISK_METRICS:
        available = ", ".join(sorted(RISK_METRICS))
        raise KeyError(f"Unknown risk metric '{name}'. Available: {available}")
    return RISK_METRICS[name]


def get_return_metric(name: str) -> RegisteredMetric:
    """Look up a registered return metric by name."""
    if name not in RETURN_METRICS:
        available = ", ".join(sorted(RETURN_METRICS))
        raise KeyError(f"Unknown return metric '{name}'. Available: {available}")
    return RETURN_METRICS[name]


@register_return_metric(
    name="arithmetic_mean",
    label="Annualized Mean Return",
    description="Historical arithmetic average return scaled to annual units.",
)
def arithmetic_mean_return(weights: np.ndarray, ctx: MetricContext) -> np.ndarray:
    """Compute annualized arithmetic expected return: w @ mu_annual."""
    w = np.atleast_2d(weights)
    return w @ ctx.mean_annual


@register_return_metric(
    name="cagr",
    label="Annualized Geometric (CAGR)",
    description="Historical compound annual growth rate over the lookback window.",
)
def cagr_return(weights: np.ndarray, ctx: MetricContext) -> np.ndarray:
    """Compute historical annualized geometric return (CAGR) for each weight row."""
    w = np.atleast_2d(weights)
    port_returns = w @ ctx.returns.T  # shape (M, T)
    clipped = np.maximum(port_returns, -0.999999)
    log_growth = np.log1p(clipped).mean(axis=1) * ctx.periods_per_year
    return np.expm1(log_growth)


@register_return_metric(
    name="capm",
    label="CAPM Expected Return",
    description="R_f + β (E[R_m] - R_f) using OLS betas vs the configured market benchmark.",
)
def capm_return(weights: np.ndarray, ctx: MetricContext) -> np.ndarray:
    """Compute CAPM expected return: w @ (R_f + β (E[R_m] - R_f)).

    Betas and the market premium come from ``MetricContext`` (benchmark series
    supplied when the context was built). Portfolio beta is the weight-average
    of asset betas, so this equals R_f + β_p (E[R_m] - R_f).
    """
    if ctx.capm_expected_annual is None or ctx.betas is None:
        raise ValueError(
            "CAPM return metric requires market benchmark returns in MetricContext. "
            "Ensure a benchmark_ticker is configured and passed into from_returns()."
        )
    w = np.atleast_2d(weights)
    return w @ ctx.capm_expected_annual


@register_risk_metric(
    name="parametric_cvar",
    label="Parametric CVaR (Gaussian)",
    description="Annualized Conditional Value at Risk from historical covariance and mean.",
)
def parametric_cvar(weights: np.ndarray, ctx: MetricContext) -> np.ndarray:
    """Compute annualized Gaussian CVaR using historical covariance matrix.

    CVaR_alpha = -mu_annual + sigma_annual * phi(Phi^-1(1 - alpha)) / (1 - alpha)
    """
    w = np.atleast_2d(weights)
    mu_ann = w @ ctx.mean_annual
    # Vectorized quadratic form diag(W @ Cov @ W.T)
    variances = np.einsum("ij,jk,ik->i", w, ctx.cov_annual, w)
    sigma_ann = np.sqrt(np.maximum(variances, 0.0))

    tail_prob = 1.0 - ctx.confidence
    z_alpha = norm.ppf(tail_prob)
    tail_factor = norm.pdf(z_alpha) / tail_prob
    return -mu_ann + sigma_ann * tail_factor


@register_risk_metric(
    name="empirical_cvar",
    label="Empirical CVaR (Historical)",
    description="Annualized Conditional Value at Risk from historical worst-tail returns.",
)
def empirical_cvar(weights: np.ndarray, ctx: MetricContext) -> np.ndarray:
    """Compute annualized empirical CVaR from historical portfolio returns.

    Decomposes each period's tail shortfall into mean drift (scaled by P) and
    tail dispersion around the mean (scaled by sqrt(P)) so daily/monthly/yearly
    frequencies remain directly comparable on an annual basis.
    """
    w = np.atleast_2d(weights)
    port_returns = w @ ctx.returns.T  # shape (M, T)
    t_count = port_returns.shape[1]
    tail_prob = 1.0 - ctx.confidence
    tail_k = max(1, int(math.floor(tail_prob * t_count)))

    # Partition so the worst tail_k returns sit in the first tail_k columns
    partitioned = np.partition(port_returns, tail_k - 1, axis=1)
    worst_tail_mean = partitioned[:, :tail_k].mean(axis=1)

    mu_period = port_returns.mean(axis=1)
    tail_dev_period = np.maximum(mu_period - worst_tail_mean, 0.0)
    return -(mu_period * ctx.periods_per_year) + tail_dev_period * math.sqrt(ctx.periods_per_year)


@register_risk_metric(
    name="volatility",
    label="Annualized Volatility",
    description="Annualized portfolio standard deviation from historical covariance.",
)
def annualized_volatility(weights: np.ndarray, ctx: MetricContext) -> np.ndarray:
    """Compute annualized standard deviation sqrt(w^T Cov_annual w)."""
    w = np.atleast_2d(weights)
    variances = np.einsum("ij,jk,ik->i", w, ctx.cov_annual, w)
    return np.sqrt(np.maximum(variances, 0.0))


def component_parametric_cvar(weights: np.ndarray, ctx: MetricContext) -> np.ndarray:
    """Euler component parametric CVaR for one weight vector.

    Returns shape (N_assets,) contributions that sum to portfolio parametric CVaR.
    Component_i = w_i * (-mu_i + tau * (Sigma w)_i / sigma).
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size != ctx.mean_annual.size:
        raise ValueError(
            f"Weight length {w.size} does not match asset count {ctx.mean_annual.size}."
        )
    mu = ctx.mean_annual
    cov = ctx.cov_annual
    variance = float(w @ cov @ w)
    sigma = math.sqrt(max(variance, 0.0))
    tail_prob = 1.0 - ctx.confidence
    z_alpha = norm.ppf(tail_prob)
    tail_factor = float(norm.pdf(z_alpha) / tail_prob)
    if sigma <= 1e-15:
        return -w * mu
    marginal = -mu + tail_factor * (cov @ w) / sigma
    return w * marginal


def component_empirical_cvar(weights: np.ndarray, ctx: MetricContext) -> np.ndarray:
    """Euler-style component empirical CVaR for one weight vector.

    Tail membership is defined by the portfolio return path; asset contributions
    are allocated so they sum to the same annualized empirical CVaR as
    ``empirical_cvar``.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size != ctx.returns.shape[1]:
        raise ValueError(
            f"Weight length {w.size} does not match asset count {ctx.returns.shape[1]}."
        )
    port_returns = ctx.returns @ w
    t_count = int(port_returns.shape[0])
    tail_prob = 1.0 - ctx.confidence
    tail_k = max(1, int(math.floor(tail_prob * t_count)))
    tail_idx = np.argpartition(port_returns, tail_k - 1)[:tail_k]

    mean_asset = ctx.returns.mean(axis=0)
    mean_asset_tail = ctx.returns[tail_idx].mean(axis=0)
    periods = float(ctx.periods_per_year)
    sqrt_periods = math.sqrt(periods)

    mu_period = float(port_returns.mean())
    worst_tail_mean = float(port_returns[tail_idx].mean())
    if worst_tail_mean >= mu_period - 1e-15:
        return -w * mean_asset * periods
    return w * (mean_asset * (sqrt_periods - periods) - mean_asset_tail * sqrt_periods)


def component_cvar(
    weights: np.ndarray,
    ctx: MetricContext,
    risk_metric: str = "parametric_cvar",
) -> np.ndarray:
    """Component (Euler) CVaR contributions for ``weights``.

    Uses empirical decomposition when ``risk_metric`` is ``empirical_cvar``;
    otherwise parametric Gaussian components (also for non-CVaR risk metrics).
    """
    if risk_metric == "empirical_cvar":
        return component_empirical_cvar(weights, ctx)
    return component_parametric_cvar(weights, ctx)
