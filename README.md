# Stock Momentum Engine

Ranks Nifty 500 stocks every week with one strategy, **Volatility-Scaled Residual Momentum**, and contains the code
that tested it. It shows a ranking only; it never places orders. Not investment advice.

## The strategy

**Score**, using the past year without the latest month:

1. Work out the stock's Sortino ratio (return above 6% cash, divided by its downside moves).
2. Do the same for the market (the average Nifty 500 stock).
3. Measure how strongly the stock moves with the market (beta, 3 years).
4. Subtract beta x the market's ratio, which leaves what the stock did on its own.
5. Divide by the stock's own volatility.

**Rules**, checked once a week after the last close and traded at the next open:

| | |
|---|---|
| Hold | top 5, at most 3 per industry |
| Sell | when a stock ranks below 20 or leaves the Nifty 500 |
| Stricter check | when a month ends together with the week (about 5 times a year), sell below rank 10 |
| Go to cash | when the Nifty 500 is below its 100-day average |
| Stop loss | none: in tests, stops cost money without making the falls smaller |

## Results

| Rs 50,000, after trading costs | This strategy | Nifty 500, without dividends |
|---|---|---|
| Average of 100 random 20-year runs, after tax | 23.9% a year | 10.9% a year |
| Worst fall in any of those runs | -37% | -67% |
| January 2025 to December 2026, before tax | +14% in total | +6% in total |

**Do not expect the past numbers.** The version was picked by comparing 30 of them on the same 2007-2026 prices, some
failed companies are missing from the early data, and 6% cash made about 12% in 2025-2026. With only 5 stocks, one
bad company hurts.

**Use it on the Nifty 500 only.** In the same kind of test from 2013 on, it made less than simply holding the index on
both the Nifty 50 (11.0% against 11.9% a year) and the Nifty 100 (9.3% against 12.1%).

## Run it

Needs Python 3.11 or newer.

```
pip install -r requirements.txt
python -m research.resmom.lists     # first time only: old index member lists
python -m research.resmom.rank      # download prices and show this week's ranking
```

The ranking is saved in `output/resmom/ranking/n500/`. Settings are in `research/resmom/config.json`.
GitHub Actions also runs it every Sunday at 5:00pm IST and saves it to `output/runs/` on the `picks/weekly` branch.

## What is where

| Folder or file | What it does |
|---|---|
| `research/resmom/` | the live strategy: prices, score, backtest, weekly ranking |
| `research/arena/` | tests of many strategies, with costs and tax; `experiments/` holds the tests behind the choice above |
| `pipeline.py`, `backtest_run.py` | the older general screener and its backtester |
| `weekly_picker.py` | older weekly order helper for small accounts and ETFs |
| `tests/` | run with `python -m pytest` |

Everything else (other markets, all options, how the older tools work, limits) is in the
[full reference](docs/reference.md).
