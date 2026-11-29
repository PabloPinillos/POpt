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

![POpt TUI](imgs/overview.png)

## Getting Started

Add a Yahoo Finance ticker on the top left along with the fractional number of shares you hold and click 'Set' for every ticker in your portfolio. You can add tickers with 0 shares to enable them as candidates for purchase.

In simulation parameters, set:
- your cash to allocate
- the number of look back years for the historical returns, variance and covariances used in the simulation
- the frequency for those within the look back window
- the investment horizon to get the risk free rate (US treasury for that maturity, interpolated linearly if no value exists)
- the multiple of cash you'd like to invest for chosen security (to avoid the simulation finding a solution where you invest, for example, 2 euros somewhere when given 10'000)
- the risk and return functions used for the simulation
- the Conditional VaR level
- the benchmark: the Yahoo Finance ticker you will use as 'the market' (like an SP500 ETF)
- the number of simulations for the MonteCarlo generating portfolios

With all set, click on run and you get a recommendation based on the strategy you chose on 'View Strategy'. A table shows the summary of the new portfolio and what to invest in according to the model. A Portfolio Allocation Frontier graphic is created from the generated portfolios. You can open a web plot and save it to PNG.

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

