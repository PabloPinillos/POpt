"""Configuration models and TOML/YAML persistence for popt."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import tomllib
from typing import Any, Literal

import tomli_w
import yaml

Frequency = Literal["daily", "monthly", "yearly"]

VALID_FREQUENCIES: tuple[Frequency, ...] = ("daily", "monthly", "yearly")
PERIODS_PER_YEAR: dict[Frequency, int] = {
    "daily": 252,
    "monthly": 12,
    "yearly": 1,
}


@dataclass
class PortfolioConfig:
    """User configuration for portfolio holdings, simulation, and metrics."""

    holdings: dict[str, float] = field(
        default_factory=lambda: {
            "VWCE.DE": 10.0,
            "AAPL": 2.5,
            "MSFT": 1.5,
            "GLD": 0.0,
        }
    )
    cash_eur: float = 1000.0
    base_currency: str = "EUR"
    lookback_years: int = 5
    horizon_years: int = 10
    multiple_eur: float = 0.0
    auto_risk_free: bool = True
    frequency: Frequency = "daily"
    risk_metric: str = "parametric_cvar"
    return_metric: str = "arithmetic_mean"
    cvar_confidence: float = 0.95
    risk_free_rate: float = 0.025
    benchmark_ticker: str = "^GSPC"
    simulations: int = 5000
    seed: int | None = 42

    def normalized(self) -> PortfolioConfig:
        """Return a validated, normalized copy of the configuration."""
        clean_holdings: dict[str, float] = {}
        for raw_ticker, raw_shares in self.holdings.items():
            ticker = raw_ticker.strip().upper()
            if not ticker:
                raise ValueError("Ticker symbol cannot be empty.")
            shares = float(raw_shares)
            if not math.isfinite(shares) or shares < 0:
                raise ValueError(
                    f"Share count for {ticker} must be a finite non-negative number, got {raw_shares}."
                )
            clean_holdings[ticker] = clean_holdings.get(ticker, 0.0) + shares

        if not math.isfinite(self.cash_eur) or self.cash_eur < 0:
            raise ValueError(f"cash_eur must be non-negative, got {self.cash_eur}.")
        if self.lookback_years < 1:
            raise ValueError(f"lookback_years must be >= 1, got {self.lookback_years}.")
        if self.horizon_years < 1:
            raise ValueError(f"horizon_years must be >= 1, got {self.horizon_years}.")
        if not math.isfinite(self.multiple_eur) or self.multiple_eur < 0:
            raise ValueError(
                f"multiple_eur must be a finite non-negative number (0 for continuous), got {self.multiple_eur}."
            )
        if self.frequency not in VALID_FREQUENCIES:
            raise ValueError(
                f"frequency must be one of {VALID_FREQUENCIES}, got {self.frequency!r}."
            )
        if not (0.5 < self.cvar_confidence < 1.0):
            raise ValueError(
                f"cvar_confidence must be strictly between 0.5 and 1.0, got {self.cvar_confidence}."
            )
        if not math.isfinite(self.risk_free_rate):
            raise ValueError(f"risk_free_rate must be finite, got {self.risk_free_rate}.")
        if self.simulations < 1:
            raise ValueError(f"simulations must be >= 1, got {self.simulations}.")

        benchmark = self.benchmark_ticker.strip().upper()
        if not benchmark:
            raise ValueError("benchmark_ticker cannot be empty.")

        return PortfolioConfig(
            holdings=clean_holdings,
            cash_eur=float(self.cash_eur),
            base_currency=self.base_currency.strip().upper() or "EUR",
            lookback_years=int(self.lookback_years),
            horizon_years=int(self.horizon_years),
            multiple_eur=float(self.multiple_eur),
            auto_risk_free=bool(self.auto_risk_free),
            frequency=self.frequency,
            risk_metric=self.risk_metric.strip(),
            return_metric=self.return_metric.strip(),
            cvar_confidence=float(self.cvar_confidence),
            risk_free_rate=float(self.risk_free_rate),
            benchmark_ticker=benchmark,
            simulations=int(self.simulations),
            seed=self.seed,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize config to a plain dict suitable for TOML/YAML."""
        data = asdict(self.normalized())
        if data["seed"] is None:
            data.pop("seed")
        return data


def _from_dict(raw: dict[str, Any]) -> PortfolioConfig:
    defaults = PortfolioConfig()
    holdings_raw = raw.get("holdings", defaults.holdings)
    if not isinstance(holdings_raw, dict):
        raise ValueError("'holdings' must be a mapping of ticker -> fractional shares.")

    return PortfolioConfig(
        holdings={str(k): float(v) for k, v in holdings_raw.items()},
        cash_eur=float(raw.get("cash_eur", defaults.cash_eur)),
        base_currency=str(raw.get("base_currency", defaults.base_currency)),
        lookback_years=int(raw.get("lookback_years", defaults.lookback_years)),
        horizon_years=int(raw.get("horizon_years", defaults.horizon_years)),
        multiple_eur=float(raw.get("multiple_eur", defaults.multiple_eur)),
        auto_risk_free=bool(raw.get("auto_risk_free", defaults.auto_risk_free)),
        frequency=raw.get("frequency", defaults.frequency),
        risk_metric=str(raw.get("risk_metric", defaults.risk_metric)),
        return_metric=str(raw.get("return_metric", defaults.return_metric)),
        cvar_confidence=float(raw.get("cvar_confidence", defaults.cvar_confidence)),
        risk_free_rate=float(raw.get("risk_free_rate", defaults.risk_free_rate)),
        benchmark_ticker=str(raw.get("benchmark_ticker", defaults.benchmark_ticker)),
        simulations=int(raw.get("simulations", defaults.simulations)),
        seed=int(raw["seed"]) if "seed" in raw and raw["seed"] is not None else None,
    ).normalized()


def load_config(path: str | Path) -> PortfolioConfig:
    """Load portfolio configuration from a TOML or YAML file."""
    file_path = Path(path).expanduser()
    suffix = file_path.suffix.lower()
    raw_text = file_path.read_text(encoding="utf-8")

    if suffix == ".toml":
        data = tomllib.loads(raw_text)
    elif suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(raw_text) or {}
    else:
        raise ValueError(f"Unsupported config format '{suffix}'. Use .toml, .yaml, or .yml.")

    if not isinstance(data, dict):
        raise ValueError(f"Config file {file_path} must define a key-value mapping at top level.")
    return _from_dict(data)


def save_config(config: PortfolioConfig, path: str | Path) -> Path:
    """Save portfolio configuration to a TOML or YAML file."""
    file_path = Path(path).expanduser()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = file_path.suffix.lower()
    payload = config.to_dict()

    if suffix == ".toml":
        file_path.write_text(tomli_w.dumps(payload), encoding="utf-8")
    elif suffix in {".yaml", ".yml"}:
        file_path.write_text(
            yaml.safe_dump(payload, sort_keys=False, default_flow_style=False),
            encoding="utf-8",
        )
    else:
        raise ValueError(f"Unsupported config format '{suffix}'. Use .toml, .yaml, or .yml.")
    return file_path
