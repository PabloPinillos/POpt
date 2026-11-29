"""Tests for risk and return metric calculations and extensibility."""

from __future__ import annotations

import numpy as np
import pandas as pd

from popt.metrics import (
    RETURN_METRICS,
    RISK_METRICS,
    MetricContext,
    component_cvar,
    component_empirical_cvar,
    component_parametric_cvar,
    get_return_metric,
    get_risk_metric,
    register_risk_metric,
)


def _sample_context(periods_per_year: int = 252) -> MetricContext:
    rng = np.random.default_rng(123)
    returns = rng.normal(loc=0.0004, scale=0.012, size=(500, 3))
    df = pd.DataFrame(returns, columns=["A", "B", "C"])
    return MetricContext.from_returns(df, periods_per_year=periods_per_year, confidence=0.95)


def test_parametric_and_empirical_cvar_consistency() -> None:
    ctx = _sample_context(periods_per_year=252)
    weights = np.array([[1.0, 0.0, 0.0], [0.4, 0.4, 0.2], [0.0, 0.5, 0.5]])

    param = get_risk_metric("parametric_cvar").fn(weights, ctx)
    emp = get_risk_metric("empirical_cvar").fn(weights, ctx)
    vol = get_risk_metric("volatility").fn(weights, ctx)

    assert param.shape == (3,)
    assert emp.shape == (3,)
    assert vol.shape == (3,)
    assert np.all(param > 0)
    assert np.all(emp > 0)
    # For normal draws, 95% CVaR is ~2.06*sigma - mu, so reasonably close between param and emp
    assert np.allclose(param, emp, rtol=0.35)


def test_return_metrics_arithmetic_vs_cagr() -> None:
    ctx = _sample_context(periods_per_year=252)
    weights = np.array([[0.5, 0.5, 0.0]])

    arith = get_return_metric("arithmetic_mean").fn(weights, ctx)
    cagr = get_return_metric("cagr").fn(weights, ctx)

    assert arith.shape == (1,)
    assert cagr.shape == (1,)
    # Volatility drag makes geometric return <= arithmetic return
    assert cagr[0] <= arith[0]


def test_capm_return_uses_betas_and_market_premium() -> None:
    rng = np.random.default_rng(0)
    t = 800
    market = rng.normal(0.0005, 0.01, size=t)
    # Asset 0: beta≈1.5, Asset 1: beta≈0.5, Asset 2: idiosyncratic only (beta≈0)
    a0 = 1.5 * market + rng.normal(0.0, 0.002, size=t)
    a1 = 0.5 * market + rng.normal(0.0, 0.002, size=t)
    a2 = rng.normal(0.0002, 0.008, size=t)
    df = pd.DataFrame({"A": a0, "B": a1, "C": a2})
    rf = 0.03
    ctx = MetricContext.from_returns(
        df, periods_per_year=252, confidence=0.95, risk_free_rate=rf, market_returns=market
    )

    assert ctx.betas is not None and ctx.capm_expected_annual is not None
    assert ctx.market_mean_annual is not None
    assert abs(ctx.betas[0] - 1.5) < 0.05
    assert abs(ctx.betas[1] - 0.5) < 0.05
    assert abs(ctx.betas[2]) < 0.08

    premium = ctx.market_mean_annual - rf
    np.testing.assert_allclose(
        ctx.capm_expected_annual, rf + ctx.betas * premium, rtol=0, atol=1e-12
    )

    w = np.array([[0.4, 0.4, 0.2]])
    capm = get_return_metric("capm").fn(w, ctx)
    port_beta = float(w @ ctx.betas)
    expected = rf + port_beta * premium
    assert abs(capm[0] - expected) < 1e-12

    # 100% market (single-asset context) -> CAPM return equals E[R_m]
    mkt_df = pd.DataFrame({"MKT": market})
    mkt_ctx = MetricContext.from_returns(
        mkt_df, periods_per_year=252, risk_free_rate=rf, market_returns=market
    )
    mkt_ret = get_return_metric("capm").fn(np.array([[1.0]]), mkt_ctx)[0]
    assert abs(mkt_ret - mkt_ctx.market_mean_annual) < 1e-12


def test_capm_requires_market_returns() -> None:
    ctx = _sample_context()
    try:
        get_return_metric("capm").fn(np.array([[1.0, 0.0, 0.0]]), ctx)
        raise AssertionError("Expected ValueError when market returns are missing")
    except ValueError as exc:
        assert "market benchmark" in str(exc).lower() or "CAPM" in str(exc)


def test_component_cvar_sums_to_portfolio_cvar() -> None:
    ctx = _sample_context(periods_per_year=252)
    weights = np.array([0.5, 0.3, 0.2])

    param_components = component_parametric_cvar(weights, ctx)
    param_total = get_risk_metric("parametric_cvar").fn(weights.reshape(1, -1), ctx)[0]
    assert param_components.shape == (3,)
    assert abs(param_components.sum() - param_total) < 1e-10

    emp_components = component_empirical_cvar(weights, ctx)
    emp_total = get_risk_metric("empirical_cvar").fn(weights.reshape(1, -1), ctx)[0]
    assert emp_components.shape == (3,)
    assert abs(emp_components.sum() - emp_total) < 1e-10

    assert np.allclose(component_cvar(weights, ctx, "parametric_cvar"), param_components)
    assert np.allclose(component_cvar(weights, ctx, "empirical_cvar"), emp_components)
    # Non-CVaR risk metrics still get parametric components for the table columns
    assert np.allclose(component_cvar(weights, ctx, "volatility"), param_components)


def test_single_asset_context_and_custom_registration() -> None:
    df = pd.DataFrame({"ONLY": [0.01, -0.02, 0.03, 0.005, -0.01]})
    ctx = MetricContext.from_returns(df, periods_per_year=12, confidence=0.95)
    assert ctx.cov_annual.shape == (1, 1)

    w = np.array([[1.0]])
    res = get_risk_metric("parametric_cvar").fn(w, ctx)
    assert res.shape == (1,)

    @register_risk_metric("test_custom_var", "Test Custom", "Custom test metric")
    def _custom(weights: np.ndarray, c: MetricContext) -> np.ndarray:
        return np.ones(np.atleast_2d(weights).shape[0]) * 0.1

    try:
        assert "test_custom_var" in RISK_METRICS
        assert get_risk_metric("test_custom_var").fn(w, ctx)[0] == 0.1
    finally:
        RISK_METRICS.pop("test_custom_var", None)
    assert "arithmetic_mean" in RETURN_METRICS
