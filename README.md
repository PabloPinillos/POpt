# POpt - (Awesome) Portfolio Optimizer TUI

Interactive TUI financial portfolio allocation tool using EUR-denominated historical market data (`yfinance` + local SQLite cache), CVaR risk metrics, and Monte Carlo buy-only cash allocation.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

Launch the interactive TUI:

```bash
popt
# or preload a config file:
popt --config portfolios/portfolio.example.toml
```

Run headless & export a high-res Matplotlib chart:

```bash
popt --config portfolios/portfolio.example.toml --headless --save frontier.png
```

## Custom Risk & Return Functions

You can add your own vectorized functions using `@register_risk_metric` and `@register_return_metric` from `popt.metrics` and pass `--metrics-file my_metrics.py`:

```python
import numpy as np
from popt.metrics import MetricContext, register_risk_metric

@register_risk_metric("downside_dev", "Downside Deviation", "Annualized semi-deviation below risk-free rate")
def downside_dev(weights: np.ndarray, ctx: MetricContext) -> np.ndarray:
    w = np.atleast_2d(weights)
    port_r = w @ ctx.returns.T
    rf_period = ctx.risk_free_rate / ctx.periods_per_year
    shortfall = np.minimum(port_r - rf_period, 0.0)
    return np.sqrt((shortfall ** 2).mean(axis=1) * ctx.periods_per_year)
```
