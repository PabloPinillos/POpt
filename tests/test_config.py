"""Tests for portfolio config persistence and validation."""

from __future__ import annotations

from pathlib import Path
import pytest

from popt.config import PortfolioConfig, load_config, save_config


def test_config_roundtrip_toml_and_yaml(tmp_path: Path) -> None:
    cfg = PortfolioConfig(
        holdings={"vwce.de": 5.25, "gld": 0.0},
        cash_eur=1500.0,
        lookback_years=3,
        horizon_years=7,
        bucket_size_pct=10.0,
        auto_risk_free=False,
        frequency="monthly",
        risk_metric="empirical_cvar",
        return_metric="cagr",
        cvar_confidence=0.99,
        risk_free_rate=0.03,
        benchmark_ticker="^GSPC",
        simulations=2000,
        seed=7,
    )

    toml_path = tmp_path / "portfolio.toml"
    yaml_path = tmp_path / "portfolio.yaml"

    save_config(cfg, toml_path)
    save_config(cfg, yaml_path)

    loaded_toml = load_config(toml_path)
    loaded_yaml = load_config(yaml_path)

    assert loaded_toml.holdings == {"VWCE.DE": 5.25, "GLD": 0.0}
    assert loaded_toml.cash_eur == 1500.0
    assert loaded_toml.horizon_years == 7
    assert loaded_toml.bucket_size_pct == 10.0
    assert loaded_toml.auto_risk_free is False
    assert loaded_toml.frequency == "monthly"
    assert loaded_toml == loaded_yaml


def test_config_validation_errors() -> None:
    with pytest.raises(ValueError):
        PortfolioConfig(holdings={"AAPL": -1.0}).normalized()

    with pytest.raises(ValueError):
        PortfolioConfig(cash_eur=-10.0).normalized()

    with pytest.raises(ValueError):
        PortfolioConfig(cvar_confidence=0.4).normalized()

    with pytest.raises(ValueError):
        PortfolioConfig(horizon_years=0).normalized()

    with pytest.raises(ValueError):
        PortfolioConfig(bucket_size_pct=-5.0).normalized()

    with pytest.raises(ValueError):
        PortfolioConfig(bucket_size_pct=15.0).normalized()

    with pytest.raises(ValueError):
        PortfolioConfig(frequency="hourly").normalized()  # type: ignore[arg-type]
