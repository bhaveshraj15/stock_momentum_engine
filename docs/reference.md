# Full reference

The details behind the short [README](../README.md): screener, filters, command options, backtester, other markets and limits.

A systematic momentum screener for equities and ETFs. Fetches price data, applies a configurable stack of gate filters and scoring filters, and produces a ranked list of picks — automatically every Sunday via GitHub Actions.

---

## Table of Contents

- [How It Works](#how-it-works)
- [Methodology](#methodology)
- [Getting Started](#getting-started)
- [Running the Pipeline](#running-the-pipeline)
- [CLI Reference](#cli-reference)
- [Filters Reference](#filters-reference)
- [Universes](#universes)
- [Backtesting](#backtesting)
- [Weekly Automation](#weekly-automation)
- [Known Limitations](#known-limitations)
- [Assumptions](#assumptions)
- [Contributing](#contributing)
- [Project Structure](#project-structure)
- [Acknowledgements](#acknowledgements)

---

## How It Works

```
Universe (YAML)
    ↓
Fetcher — downloads OHLCV price data (yfinance, cached)
    ↓
Gate Filters — hard boolean pass/fail (AND logic)
    TrendFilter       → Close >= EMA50 >= EMA100
    MinReturnFilter   → 1-year return >= rfr (per-universe)
    ↓
Scoring Filters — continuous signal (higher = better)
    MomentumFilter    → sum-of-ordinal-ranks across 3m/6m/9m/12m periods
    VolumeFilter      → volume trend multiplier (weight 0.3)
    ↓
Percentile-rank normalise → weighted average → final_score → rank
    ↓
DiversificationFilter — greedy rank-aware deduplication
    Remove correlated near-clones, keep the higher-ranked one
    ↓
Ranked picks → CSV + Markdown report
```

---

## Methodology

### Why Momentum?

Momentum — the tendency of assets that have performed well recently to continue outperforming — is one of the most robust and well-documented anomalies in financial markets. First formalised by Jegadeesh & Titman (1993), it has been replicated across asset classes, geographies, and time periods.

This engine implements a systematic momentum strategy with three layers of signal validation:

1. **Trend confirmation** — the stock must be above its EMA50 and EMA100 (configurable, default 50/100)
2. **Momentum scoring** — rank by risk-adjusted returns over multiple lookback periods
3. **Volume confirmation** — price moves backed by growing volume are more reliable

### Scoring Modes

**Returns mode** (`--mode returns`)
Simple percentage return over each lookback period. Fast, interpretable, matches the original notebook logic exactly.

```
score = (Close[-1] / Close[-window_start]) - 1
```

**Sharpe mode** (`--mode sharpe`)
Risk-adjusted return — divides cumulative return by annualised volatility. Penalises volatile stocks even if they have high raw returns.

```
sharpe = (sum(daily_returns) - rfr * period/12) / (std(daily_returns) * sqrt(n_days))
```

**Sortino mode** (`--mode sortino`)
Like Sharpe but only penalises downside volatility. Stocks with many small up days and few large down days score well.

```
sortino = (sum(daily_returns) - rfr * period/12) / (downside_std * sqrt(n_days))
```

### Multi-Period Scoring

Each scoring mode runs across four lookback periods (default: 3m, 6m, 9m, 12m). Rather than averaging raw scores — which lets a single strong month dominate — the engine ranks all tickers independently for each period and sums the ordinal ranks. The ticker with the lowest rank sum wins: it was consistently near the top across all timeframes, not just a flash performer in one.

```
period_scores:   3M    6M    9M   12M
  TCS          2.1   0.3   0.2   0.1   ← strong 3M, weak everywhere else
  INFY         0.8   0.7   0.8   0.7   ← consistently solid

rank each period:
  TCS          1     3     3     3     → sum = 10  (loses)
  INFY         2     1     1     1     → sum =  5  (wins)
```

### Volume Confirmation

The volume scorer computes:
```
vol_trend   = avg_volume_21d / avg_volume_252d
consistency = avg_volume_63d / avg_volume_252d
vol_score   = vol_trend * sqrt(consistency)
```

`vol_score > 1` means price move is backed by growing volume — more trustworthy momentum.
`vol_score < 1` means price move on declining volume — penalised.

Volume is weighted at 30% relative to momentum (70%) in the composite score. This breaks ties in favour of higher-volume stocks without overriding the momentum signal.

### Diversification

After scoring and ranking, a greedy rank-aware deduplication step removes correlated near-clones. If two stocks have correlation > 0.85 over the last 6 months, only the higher-ranked one survives. This prevents the portfolio from being dominated by a single sector.

---

## Getting Started

### Prerequisites

- Python 3.11+
- Internet connection (for yfinance price fetches)

### Installation

```bash
git clone https://github.com/bhaveshraj15/stock_momentum_engine.git
cd stock_momentum_engine
pip install -r requirements.txt
```

### Quick Start

```bash
# Run with all defaults — Nifty 50, returns mode, top 10
python pipeline.py

# Run on ETF India universe, sharpe mode
python pipeline.py --universe config/universes/etf_india_2026.yaml --mode sharpe

# Run all three modes on DAX 40, top 5 picks
python pipeline.py --universe config/universes/dax40.yaml --mode returns --top-n 5
python pipeline.py --universe config/universes/dax40.yaml --mode sharpe  --top-n 5
python pipeline.py --universe config/universes/dax40.yaml --mode sortino --top-n 5
```

---

## Running the Pipeline

### Basic Usage

```bash
python pipeline.py [options]
```

Output is printed to the console and saved as a CSV to `output/runs/`.

### Common Recipes

```bash
# Fresh run ignoring cache
python pipeline.py --refresh

# Only passing tickers in the CSV, top 10
python pipeline.py --passing-only --top-n 10

# Add volume buildup gate (strict — removes flat-volume stocks)
python pipeline.py --volume-confirm

# Pure momentum ranking, no volume scorer
python pipeline.py --no-volume-score

# Skip diversification
python pipeline.py --no-diversify

# Skip all gate filters (score the entire universe)
python pipeline.py --no-gates

# Custom lookback periods
python pipeline.py --lookbacks 3 6 9 12

# Correlation pre-filter for large universes
python pipeline.py --universe config/universes/etf_india_2026.yaml --corr-filter
```

---

## CLI Reference

### Universe & Data

| Flag | Default | Description |
|------|---------|-------------|
| `--universe` | `config/universes/nifty50.yaml` | Path to universe YAML |
| `--lookback-days` | `730` | Days of price history to fetch |
| `--refresh` | `false` | Force re-download, ignore cache |
| `--cache-dir` | `data/cache` | Cache directory |

### Scoring

| Flag | Default | Description |
|------|---------|-------------|
| `--mode` | `returns` | Scoring mode: `returns`, `sharpe`, `sortino` |
| `--lookbacks` | `3 6 9 12` | Lookback periods in months |
| `--no-volume-score` | off | Disable volume scorer (on by default at 0.3 weight) |
| `--volume-weight` | `0.3` | Weight of volume scorer relative to momentum |

### Gate Filters

| Flag | Default | Description |
|------|---------|-------------|
| `--no-gates` | off | Skip all gate filters |
| `--ema-fast` | `50` | Fast EMA span for TrendFilter |
| `--ema-slow` | `100` | Slow EMA span for TrendFilter |
| `--volume-confirm` | off | Add volume buildup gate: vol_21d > vol_63d > vol_252d (opt-in) |

### Output

| Flag | Default | Description |
|------|---------|-------------|
| `--output` | `csv` | Output format: `csv`, `numpy` |
| `--output-dir` | `output/runs` | Output directory |
| `--top-n` | all | Print/save top N tickers |
| `--passing-only` | off | CSV contains only gate-passing tickers |

### Post-Processing

| Flag | Default | Description |
|------|---------|-------------|
| `--no-diversify` | off | Skip diversification filter (on by default) |
| `--div-threshold` | `0.85` | Max correlation between final picks |
| `--max-picks` | none | Hard cap on final output size |
| `--corr-filter` | off | Apply correlation pre-filter (large universes) |
| `--ccp` | `1.75e-4` | Correlation cap parameter for `--corr-filter` |

### Misc

| Flag | Default | Description |
|------|---------|-------------|
| `-v, --verbose` | off | Enable debug logging |

---

## Filters Reference

### Gate Filters (pass/fail)

Default gate stack (2 filters, AND logic):

| Filter | Params | What It Checks |
|--------|--------|----------------|
| `TrendFilter` | EMA 50/100 (configurable) | Close >= EMA50 >= EMA100 |
| `MinReturnFilter` | min_return=rfr (from universe YAML) | 1-year return >= threshold |

Additional filters available but not in defaults:

| Filter | What It Checks |
|--------|----------------|
| `High52wFilter` | Close within 20% of 52-week high |
| `UpDaysFilter` | >= 50% positive days in last 6 months |
| `VolumeFilter (confirm)` | vol_21d > vol_63d > vol_252d — opt-in via `--volume-confirm` |

All gates use AND logic. Tickers with insufficient price history are excluded rather than using partial data.

### Scoring Filters (continuous)

| Filter | Weight | What It Scores |
|--------|--------|---------------|
| `MomentumFilter` | 0.7 | Sum-of-ordinal-ranks across 3m/6m/9m/12m periods |
| `VolumeFilter (score)` | 0.3 | Volume trend confirmation multiplier |

Scorer outputs are percentile-rank normalised to (0, 1] before combining — outlier-immune and scale-independent. Weights are applied per-ticker using only scorers that produced a valid signal.

### Post-Scoring Filters

| Filter | Default Params | What It Does |
|--------|---------------|--------------|
| `DiversificationFilter` | threshold=0.85, window=126 | Greedy rank-aware deduplication |
| `CorrelationFilter` | ccp=1.75e-4, window=252 | Universe pre-screen (opt-in, large universes) |

---

## Universes

Universes are defined as YAML files in `config/universes/`. Each file specifies a name and a list of ticker symbols.

```yaml
meta:
  name: "Nifty 50"
  exchange: "NSE"
  currency: "INR"
  rfr: 0.065       # risk-free rate — used in Sharpe/Sortino and gate filter
  suffix: ".NS"

tickers:
  - RELIANCE.NS
  - TCS.NS
  - HDFCBANK.NS
  ...
```

### Available Universes

| File | Description |
|------|-------------|
| `nifty50.yaml` | Nifty 50 — Indian large-cap equities |
| `etf_india_2026.yaml` | Indian ETF universe |
| `dax40.yaml` | DAX 40 — German large-cap equities |

### Adding a New Universe

1. Copy `config/universes/universe_template.yaml` and rename it
2. Fill in the `meta` block: `name`, `exchange`, `currency`, `rfr`, `suffix`
3. Add your tickers (inline list or `csv_source`)
4. Run: `python pipeline.py --universe config/universes/my_universe.yaml`

---

## Weekly Portfolio Picker

`weekly_picker.py` turns the screener into exact weekly orders for a small real
account: whole shares, broker costs, and a hold buffer so you rarely trade.

```
python weekly_picker.py --portfolio config/portfolios/nifty_50k.yaml          # Rs 50,000
python weekly_picker.py --portfolio config/portfolios/dax_500.yaml            # EUR 500
python weekly_picker.py --portfolio config/portfolios/dax_500.yaml --apply    # write orders into the YAML
python weekly_picker.py --portfolio config/portfolios/nifty_50k.yaml --asof 2025-06-06
```

Each portfolio YAML holds the universe, strategy, costs, and your current `cash`
and `holdings`. Keep `cash`/`holdings` in sync with your broker after each trade
(or use `--apply`, then correct for the real fills).

**Rule** (chosen by research/small_capital.py, 2013-2026, with whole shares and costs):

| Parameter | Nifty Rs 50k | DAX EUR 500 |
|---|---|---|
| Score | 12-month return ending 1 month ago | same |
| Gates (trend / min-return / volume) | off | off |
| Hold `top_n` | 8 | 4 |
| Sell when rank > `sell_rank` | 24 | 12 |
| Diversification | skip candidates with corr > 0.85 to a better-ranked one | same |
| Costs assumed | 0.17%/side + Rs 10/order | 0.1%/side + EUR 1/order |

Buys split free cash equally over the new names; a name whose single share does
not fit its cash slot is skipped for the next one. Holdings are never resized.
The replay test (`tests/test_weekly_picker.py`) checks that the picker makes the
same trades as the research simulator.

### ETF rotation (`config/portfolios/etf_50k.yaml`)

Rotates between one ETF per asset class: Indian broad and sector ETFs, gold,
silver, Nasdaq 100, S&P 500 and Hang Seng. Rankings use long histories from
`research/etf_data.py`: each ETF's own prices, with its underlying index in INR
before the ETF existed. Orders are placed in the real ETF tickers listed in
`etf_map`.

| Parameter | Value |
|---|---|
| Score | Sharpe over 6 and 12 months (ranks summed), latest month included |
| Absolute filter | hold only assets whose 12-month return > 6% (else cash / liquid ETF) |
| Hold `top_n` / `sell_rank` | 3 / 6 |
| Costs assumed | 0.1%/side + Rs 10/order |

Backtest, 2006–2026 (`research/etf_rotation.py`, `research/rotation_checks.py`; index-only
sleeves rescaled to ETF-like unit prices): about 17%/yr with a worst drop of −32%. Over the same
period the Nifty 100 momentum stocks made about 15%/yr with a worst drop of −76%, and the Sensex
about 11%/yr. When settings were chosen on 2006–2015 only, the best ten made about 16%/yr with a
worst drop of −28% in 2016–2026. Gold matters most.

Compare it with not trading at all: equal thirds of Nifty, gold and Nasdaq, rebalanced once a
year, made about 15%/yr with a worst drop of −28% (arena engine, 2006–2026). Short-term capital
gains tax (ETF holds last about 4 months) can erase the rotation's extra 2%/yr. Check your own tax
position before choosing. (A 20-strategy comparison was run and archived locally; it is not in
the repository.)

Backtest 2016-now (next-open fills, costs): Nifty ~10.9%/yr vs index ~12.4%
(index-like); DAX ~20.5%/yr vs ~8.3% (survivor universe, 4 stocks: treat with
caution). Weekly, bi-weekly and monthly checks perform about the same for this
rule because the buffer, not the calendar, decides the trading.

### Volatility-Scaled Residual Momentum, Nifty 500 (`research/resmom/`)

Ranks stocks by the part of their past-year Sortino ratio (skipping the latest month) that their beta
to the market does not explain, divided by the stock's own volatility:
`(stock's Sortino - beta x market's Sortino) / residual volatility`. It is a variant of residual
momentum (Blitz, Huij & Martens), which uses returns in place of Sortino ratios; the other markets below
still use that original score.
Built and tested on **point-in-time** index membership: `research/resmom/universe.py` rebuilds
Nifty 50 / 100 / 500 membership from archived official NSE lists (`data/universe_history/`).

| Parameter | Value |
|---|---|
| Universe | Nifty 500 members on that date |
| Hold | top 5, at most 3 per industry |
| Check / trade | every week / when the month's last trading day also ends the week, about 5 times a year (keep while rank <= 10) |
| Early exit | rank > 20 or left the index |
| Market filter | all cash while the Nifty 500 is below its 100-day average |
| Costs assumed | 0.17%/side + Rs 10/order, Rs 50,000 account, whole shares |

These settings replaced the original score with 15 stocks on 2026-12-26. They were picked by comparing
30 versions on all of 2007–2026, so **no period is left as an untouched test** and the results below
flatter them. In 100 random-order 20-year journeys (after costs and tax, Rs 50,000) this version made
23.9%/yr on average with a worst drop of −37%; the Nifty 500 index made 10.9% with −67%. With only 5
stocks, one bad company hurts more. Replayed from January 2025 to December 2026 it made 14% in total before
tax (Nifty 500: 6%; cash at 6% a year: about 12%). Stocks with no price history (delisted, merged) are a bias that
flatters the early years.

Residual momentum can also run on other markets. Except for the Nifty 500, settings were chosen on
2007–2020 only (Nifty 50: 2013–2020) and checked once on 2021–2026 (`research/resmom/config.json`).
Results are after costs, before tax:

| Market | Account | Hold | Market filter | 2007–20 CAGR / worst drop | 2021–26 CAGR / worst drop | 2021–26 equal weight |
|---|---|---|---|---|---|---|
| `n500` Nifty 500 (default) | Rs 50,000 | 5 | 100-day | 29.9% / −32.0% | 27.7% / −15.8% | 18.2% |
| `n500` before 2026-12-26 | Rs 50,000 | 15 | 100-day | 25.0% / −28.9% | 28.6% / −20.5% | 18.2% |
| `n100` Nifty 100 | Rs 50,000 | 10 | 100-day | 17.9% / −24.1% | 10.4% / −15.6% | 15.8% |
| `n50` Nifty 50 | Rs 50,000 | 15 | none | 15.3% / −33.5% | 15.1% / −24.7% | 16.4% |
| `etf` India-listed ETFs | Rs 50,000 | 5 | 200-day | 13.3% / −14.6% | 13.6% / −14.5% | 18.0% |
| `dax` DAX 40 | EUR 500, fractional shares | 5 | 200-day | 4.5% / −30.9% | 17.9% / −18.6% | 13.3% |

Only the Nifty 500 beat its equal-weight basket in both periods; the others are there to compare.
The DAX list is today's members (survivor-biased). ETF signals use each asset class's long
history; orders name the ETF to buy and are sized on its real price.

```
python -m research.resmom.lists                    # archived NSE index lists (not in git)
python -m research.resmom.data                     # download prices for every past and present member
python -m research.resmom.study grid n500          # development-period grid (2007-2020)
python -m research.resmom.rank                     # weekly: Nifty 500 ranking only, no portfolio
python -m research.resmom.rank --universe sp500    # any market key on this page, or all
python -m research.resmom.live                     # optional: paper account + orders (same --universe choices)
python -m research.resmom.tracker                  # Excel/Google Sheets tracker, Nifty 500 (needs openpyxl)
```

`mdax`, `eurostoxx50`, `sp500`, `nasdaq100` and `nikkei225` are **ranking only**: they use today's
member lists (`config/universes/<market>_2026-12.yaml`, update them when an index changes), have no
backtest or paper account, and show the Nifty 500's 100-day market filter for information only.

Paper accounts live in `output/resmom/paper/<market>/`. The weekly GitHub Actions run
(`.github/workflows/weekly_picks.yml`) writes only the ranking, as
`resmom_<market>_ranking_<date>.md` on the `picks/weekly` branch. CSV files are never committed.

---

## Backtesting

The backtest engine replays the screener over history. At every rebalance date it runs the exact same gate → scorer → diversification stack as `pipeline.py`, but only on prices up to that date, then trades a simulated cash account to the new picks. Read [Rebalancing Mechanics](#rebalancing-mechanics) and [Timing and Lookahead](#timing-and-lookahead) before trusting the numbers — the portfolio logic has a few behaviours that change what the results mean.

### How It Works

The engine (`backtest/engine.py`) fetches prices once, then makes two passes.

```
Fetch once: [start − lookback_days − 60 days  →  end]   (warm-up + backtest window)

Pass 1 — signals (once per rebalance date R)
    prices.loc[:R]                ← all history up to AND including R's close
        ↓
    Gates → Scorers → rank        (same Scorer as pipeline.py)
        ↓
    DiversificationFilter         (unless --no-diversify)
        ↓
    first top_n accepted picks → selected_on[R]

Pass 2 — simulation (every trading day in [start, end])
    if day is a rebalance date:
        Portfolio.rebalance_to(selected_on[day], closes_on_day)   ← sell exits, buy entries
    Portfolio.update_prices(closes_on_day)                        ← mark to market, NAV snapshot

Equity curve = daily NAV / initial_cash × 100   (anchored at 100 on the day before start)
```

The components:

| File | Role |
|------|------|
| `backtest_run.py` | CLI — builds a `BacktestEngine`, prints the summary, optionally writes CSVs |
| `backtest/engine.py` | Fetches data, generates rebalance dates, runs both passes |
| `backtest/portfolio.py` | Cash account — buys, sells, holdings, closed round-trips, daily NAV |
| `backtest/metrics.py` | Total return, CAGR, max drawdown, Sharpe, Calmar from the equity curve |
| `backtest/result.py` | `BacktestResult` — `summary()`, `to_csv()`, holds the `Portfolio` |
| `backtest/reporter.py` | Human-readable rebalance blocks for `--verbose-rebalance` |

### Rebalance Dates

A rebalance happens on the first trading day on or after each period boundary inside `[start, end]`:

| `--rebalance` | Boundary |
|---------------|----------|
| `weekly` | Every Monday |
| `monthly` | 1st of each month |
| `quarterly` | 1st of Jan / Apr / Jul / Oct |

The portfolio holds cash until the first rebalance date. With `--start 2018-01-15 --rebalance monthly`, nothing is bought until early February, and that cash period counts toward CAGR.

A rebalance is skipped (logged, and marked `skipped` in the rebalance log) if the price slice has fewer than `max(22, longest_lookback × 21 + 2)` rows. With the default `--lookback-days 730` this doesn't happen.

### Rebalancing Mechanics

`Portfolio.rebalance_to()` compares current holdings with the new picks and splits tickers into three groups:

| Group | Definition | Action |
|-------|-----------|--------|
| **Exit** | Held, not in new picks | Sold in full at the rebalance day's close |
| **Hold** | Held and still in new picks | **Left untouched** — same share count, not resized |
| **Enter** | In new picks, not held | All cash on hand (sale proceeds + any leftover cash) split equally across them |

This has consequences that differ from a textbook equal-weight momentum portfolio:

**Weights drift — it is not equal-weight.** Only the first rebalance is equally weighted. After that, surviving positions keep whatever weight the market gave them. Example: two equal positions A and B; A doubles; at the next rebalance B is swapped for C. Result: **A = 67%, C = 33%**. Winners grow into large positions, so concentration rises over time.

**Shrinking pick lists leave cash idle.** If you hold 10 names and only 4 pass the gates — all 4 already held — the other 6 are sold and the proceeds sit in cash until a later rebalance introduces a new name.

**An empty pick list does nothing.** If no ticker passes the gates, or the scorer raises an exception (caught in `_select_tickers` and logged as `Scorer failed on slice`), `rebalance_to` returns early **without selling anything**. The portfolio keeps last period's holdings. In a broad sell-off where every stock fails the trend gate, the backtest stays fully invested in stale picks rather than moving to cash.

**Whole shares only.** Entry quantity is `int(cash_per_ticker / price)`; the remainder stays as cash.

**No transaction costs.** `Portfolio` supports a `fees_pct` parameter, but the engine does not pass it and there is no CLI flag, so every backtest runs with zero fees and zero slippage. This favours high-turnover configurations — weekly rebalancing in particular.

### Timing and Lookahead

The scorer never sees prices after the rebalance date, but it **does** see the rebalance day's own close, and trades fill at that same close. This is same-bar execution: in practice you cannot observe a closing price and still trade at it. The live workflow (score on Sunday, trade Monday) fills at a different price than the backtest assumes.

`--lookback-days` sets how much warm-up history is fetched before `start`. The scorer's slice is not a rolling window: it starts at the fetch start and grows with each rebalance, so later rebalances see more history. The filters mostly read trailing windows (up to 12 months for momentum, 252 days for the return gate and volume scorer), so the main effect of extra history is on the EMA warm-up in `TrendFilter`.

### Running a Backtest

```bash
# Basic run — Nifty 50, 2018–2024, monthly rebalance
python backtest_run.py \
    --universe config/universes/nifty50.yaml \
    --start 2018-01-01 \
    --end   2024-12-31

# Sharpe mode, weekly rebalance, top 5 picks, compared to the Nifty 50 index
python backtest_run.py \
    --universe config/universes/nifty50.yaml \
    --start 2018-01-01 --end 2024-12-31 \
    --mode sharpe --rebalance weekly --top-n 5 \
    --benchmark "^NSEI"

# No gate filters, no diversification — score the full universe
python backtest_run.py \
    --start 2018-01-01 --end 2024-12-31 \
    --no-gates --no-diversify

# Print every rebalance (sells, buys, holdings) and save all outputs to CSV
python backtest_run.py \
    --start 2018-01-01 --end 2024-12-31 \
    --verbose-rebalance --output csv
```

### Using It from Python

```python
from backtest import BacktestEngine

engine = BacktestEngine(
    universe  = "config/universes/dax40.yaml",
    start     = "2019-01-01",
    end       = "2024-12-31",
    top_n     = 5,
    rebalance = "monthly",
    mode      = "sortino",
    benchmark = "^GDAXI",
)
result = engine.run()

print(result.summary())                 # metrics table, strategy vs benchmark
result.metrics                          # {"cagr": ..., "max_drawdown": ..., "sharpe": ...}
result.equity_curve                     # daily NAV index, starts at 100
result.rebalance_log                    # one row per rebalance: selected, n_passed, skipped
result.portfolio.closed_positions_df    # every round-trip with realized P&L
result.to_csv("output/backtests")
```

The `BacktestEngine` constructor defaults are not guaranteed to match the CLI defaults above. Pass every option explicitly, especially `volume_confirm`.

### Backtest CLI Reference

| Flag | Default | Description |
|------|---------|-------------|
| `--universe` | `config/universes/nifty50.yaml` | Path to universe YAML |
| `--start` | required | Backtest start date `YYYY-MM-DD` |
| `--end` | required | Backtest end date `YYYY-MM-DD` |
| `--initial-cash` | `1,000,000` | Starting cash for portfolio simulation |
| `--top-n` | `10` | Maximum tickers to hold per period |
| `--rebalance` | `monthly` | `weekly`, `monthly`, `quarterly` |
| `--mode` | `returns` | Scoring mode: `returns`, `sharpe`, `sortino` |
| `--lookbacks` | `3 6 9 12` | Lookback periods in months |
| `--lookback-days` | `730` | Days of warm-up history fetched before `--start` |
| `--ema-fast` | `50` | Fast EMA span for TrendFilter |
| `--ema-slow` | `100` | Slow EMA span for TrendFilter |
| `--no-gates` | off | Skip all gate filters |
| `--volume-confirm` | off | Add volume buildup gate (opt-in) |
| `--no-volume-score` | off | Disable volume scorer |
| `--volume-weight` | `0.3` | Weight of volume scorer |
| `--no-diversify` | off | Skip diversification filter |
| `--div-threshold` | `0.85` | Max correlation between final picks |
| `--max-picks` | none | Hard cap on accepted tickers inside the diversification filter (applied before `--top-n`) |
| `--benchmark` | none | Benchmark ticker (e.g. `^NSEI`, `^GDAXI`) — buy-and-hold on its close |
| `--cache-dir` | `data/cache` | Cache directory |
| `--output` | none | `csv` — save all outputs |
| `--output-dir` | `output/backtests` | Directory for CSV outputs |
| `--verbose-rebalance` | off | Print a block for each rebalance: sells, buys, holdings, cash |
| `-v, --verbose` | off | Enable debug logging |

### Metrics

All metrics are computed from the daily equity curve by `backtest/metrics.py`. The benchmark, if given, is treated as buy-and-hold on its close and gets the same metrics.

| Metric | Calculation |
|--------|-------------|
| Total Return | `final / initial − 1` |
| CAGR | `(final / initial) ^ (1 / years) − 1`, with years = calendar days / 365.25 |
| Max Drawdown | Worst peak-to-trough fall of the equity curve |
| Sharpe Ratio | `mean(daily return − daily rfr) × 252 / (std(daily return) × √252)`, rfr from the universe YAML |
| Calmar Ratio | CAGR / absolute value of Max Drawdown |

### Console Output

A run prints the metrics table (strategy vs benchmark), final NAV, cash, realized and unrealized P&L, trade and position counts, rebalances (and how many were skipped), then open holdings and the 10 most recent closed positions.

### Output Files (with `--output csv`)

```
output/backtests/
  backtest_<universe>_<ts>_equity.csv        — daily equity index, daily returns, benchmark
  backtest_<universe>_<ts>_rebalances.csv    — one row per rebalance date with picks
  portfolio_<ts>_holdings.csv                — open positions at the end date
  portfolio_<ts>_transactions.csv            — every buy and sell
  portfolio_<ts>_closed_positions.csv        — closed round-trips with P&L and holding days
  portfolio_<ts>_nav_history.csv             — daily cash, invested value, positions, P&L
```

---

## Weekly Automation

Every Sunday at 5:00pm IST GitHub Actions ranks the Nifty 500 by Volatility-Scaled Residual Momentum and commits
the ranking (no portfolio or orders) to the `picks/weekly` branch (main stays clean). It downloads the archived
NSE index lists (cached between runs) and fresh prices; no CSV files are committed.

### Manual Trigger

Go to **Actions** → **Weekly Residual Momentum Ranking** → **Run workflow** and pick the market:
`n500` (default), `n100`, `n50`, `etf`, `dax`, `mdax`, `eurostoxx50`, `sp500`, `nasdaq100`,
`nikkei225` or `all`.

### Viewing the Ranking

Switch to the `picks/weekly` branch and open `output/runs/resmom_<market>_ranking_YYYYMMDD.md`.

---

## Known Limitations

**Survivorship bias**
Universe files contain current index constituents. Stocks that were delisted or removed from the index during the backtest period are not included, which overstates historical performance.

**Look-ahead bias**
All filters use data available at the time of scoring. However, yfinance adjusted close prices are adjusted retroactively for splits and dividends — historical prices may differ from what was available in real time. In the backtest, picks are scored on the rebalance day's close and filled at that same close (see [Timing and Lookahead](#timing-and-lookahead)).

**Data quality**
yfinance is not a professional data source. Missing bars, incorrect splits, and stale prices are possible, especially for less liquid tickers. Always sanity-check picks before trading.

**Execution assumptions**
The engine assumes you can buy at Monday's open at the price seen on Sunday. In reality, gaps, liquidity constraints, and market impact will affect execution, especially for smaller ETFs.

**No transaction costs in backtests**
Backtests run with zero fees and zero slippage. `Portfolio` accepts `fees_pct`, but nothing wires it to the engine or CLI. Results overstate returns, most of all for weekly rebalancing and small `--top-n`.

**No position sizing**
The screener ranks picks but does not size positions. In the backtest, new entries get equal shares of available cash, but existing holdings are never resized, so weights drift toward past winners (see [Rebalancing Mechanics](#rebalancing-mechanics)). Risk-based sizing (e.g. volatility targeting, Kelly) is not implemented.

**Backtest never goes to cash on an empty signal**
If no ticker passes the gates at a rebalance, the backtest keeps the previous holdings instead of selling them.

---

## Assumptions

| Assumption | Value | Reason |
|------------|-------|--------|
| Risk-free rate | per-universe YAML (`rfr`) | INR=6.5%, EUR=4%, USD=5% — set in universe metadata |
| Trading days per year | 252 | Market standard |
| Trading days per month | 21 | 252 / 12 approximation |
| Minimum volume | 100,000 | Liquidity floor from original notebook |
| Diversification threshold | 0.85 | Standard near-clone removal |
| Volume scorer weight | 0.3 | Confirmation signal, not primary signal |
| Backtest fill price | Close of the rebalance day | Same bar the signal was computed on |
| Backtest fees / slippage | 0 | `fees_pct` exists in `Portfolio` but is not exposed |
| Backtest share quantity | Whole shares, rounded down | Leftover cash stays uninvested |

---

## Contributing

### Adding a New Filter

All filters inherit from `BaseFilter` (`filters/base_filter.py`). Implement two methods:

```python
from filters.base_filter import BaseFilter
import pandas as pd

class MyFilter(BaseFilter):

    def compute(self, prices: pd.DataFrame) -> pd.Series:
        # Return a float score per ticker (higher = better)
        # Return NaN for tickers that cannot be scored
        ...

    def filter(self, scores: pd.Series) -> pd.Series:
        # Return True for tickers that pass, False for those that don't
        # For pure scorers (no hard gate), return all True
        ...
```

Then register it in `filters/__init__.py` and wire it into `pipeline.py`.

### Code Conventions

- All filter params go through `self.params` dict — no hardcoded values in logic
- Insufficient history → return `NaN`, never fall back to partial data
- Gate filters override `apply()` directly; scorers use `compute()` + `filter()`
- Log at `DEBUG` for per-ticker detail, `INFO` for summary counts

---

## Project Structure

```
stock_momentum_engine/
├── pipeline.py                  Screener — fetch, filter, score, export
├── backtest_run.py              Single backtest run CLI
├── config/
│   └── universes/               Universe YAML files
│       ├── nifty50.yaml
│       ├── etf_india_2026.yaml
│       └── dax40.yaml
├── data/
│   ├── fetcher.py               yfinance downloader with caching
│   ├── loader.py                Universe YAML loader
│   └── cache/                   Cached price data (gitignored)
├── filters/
│   ├── base_filter.py           Abstract base class
│   ├── trend_filter.py          EMA alignment gate
│   ├── high52w_filter.py        52-week high proximity gate (opt-in)
│   ├── min_return_filter.py     Minimum return gate
│   ├── up_days_filter.py        Up-days breadth gate (opt-in)
│   ├── volume_filter.py         Volume gate / confirm / scorer
│   ├── momentum_filter.py       Sum-of-ranks momentum scorer
│   ├── correlation_filter.py    Universe pre-screen
│   └── diversification_filter.py Post-scorer deduplication
├── scoring/
│   └── scorer.py                Orchestrates gates + scorers → ranked output
├── backtest/
│   ├── engine.py                Walk-forward backtest engine
│   ├── portfolio.py             Position sizing, execution, NAV tracking
│   ├── metrics.py               CAGR, Sharpe, Calmar, drawdown
│   ├── result.py                Result container — summary(), to_csv()
│   └── reporter.py              Verbose rebalance block formatter
├── output/
│   ├── exporter.py              CSV and numpy export
│   ├── runs/                    Screener output (gitignored except picks/weekly)
│   └── backtests/               Backtest output CSVs (gitignored)
├── scripts/
│   └── generate_report.py       Markdown report generator
└── .github/
    └── workflows/
        └── weekly_picks.yml     Sunday automation workflow
```

---

## Acknowledgements

- **yfinance** — price data
- **pandas / numpy** — data processing
- **Jegadeesh & Titman (1993)** — "Returns to Buying Winners and Selling Losers" — foundational momentum paper
- **Asness, Moskowitz & Pedersen (2013)** — "Value and Momentum Everywhere" — cross-asset momentum evidence
- **FactorLab Capital Services** ([factorlab.smallcase.com](https://factorlab.smallcase.com)) — original inspiration for the momentum factor methodology and Indian market application
