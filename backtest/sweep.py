"""
backtest/sweep.py
-----------------
Run many BacktestEngine configurations in parallel and find the Pareto front.

Workers are separate processes (ProcessPoolExecutor). The worker function
lives in this module rather than in a notebook cell because Windows starts
workers with "spawn", which can only pickle functions importable by name.

Usage
-----
    from backtest.sweep import expand_grid, warm_cache, run_sweep, pareto_mask

    scenarios = expand_grid(
        base={"universe": "config/universes/nifty50.yaml",
              "start": "2020-01-01", "end": "2024-12-31", "benchmark": "^NSEI"},
        grid={"mode": ["returns", "sharpe"], "top_n": [5, 10]},
    )
    warm_cache(scenarios)                       # download once, serially
    rows = list(run_sweep(scenarios, n_workers=4))
"""

import itertools
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import timedelta
from typing import Dict, Iterator, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Every BacktestEngine constructor argument a scenario may set.
ENGINE_ARGS = (
    "universe", "start", "end", "top_n", "rebalance", "lookback_days", "mode",
    "lookbacks", "no_gates", "ema_fast", "ema_slow", "volume_confirm",
    "no_volume_score", "volume_weight", "no_diversify", "div_threshold",
    "max_picks", "benchmark", "initial_cash", "cache_dir",
)

# CLI defaults from backtest_run.py. Scenarios start from these so a sweep
# matches the CLI even where BacktestEngine's own defaults differ.
CLI_DEFAULTS = {
    "top_n":           10,
    "rebalance":       "monthly",
    "lookback_days":   730,
    "mode":            "returns",
    "lookbacks":       [3, 6, 9, 12],
    "no_gates":        False,
    "ema_fast":        50,
    "ema_slow":        100,
    "volume_confirm":  False,
    "no_volume_score": False,
    "volume_weight":   0.3,
    "no_diversify":    False,
    "div_threshold":   0.85,
    "max_picks":       None,
    "benchmark":       None,
    "initial_cash":    1_000_000,
    "cache_dir":       "data/cache",
}


# ---------------------------------------------------------------------------
# Building scenarios
# ---------------------------------------------------------------------------

def expand_grid(base: Dict, grid: Dict[str, list]) -> List[Dict]:
    """
    Cartesian product of `grid` on top of CLI_DEFAULTS and `base`.

    A grid value may be a dict of several engine args that must move together,
    e.g. {"universe": [{"universe": "...dax40.yaml", "benchmark": "^GDAXI"}]}.
    """
    unknown = (set(base) | set(grid)) - set(ENGINE_ARGS)
    if unknown:
        raise ValueError(f"Not BacktestEngine arguments: {sorted(unknown)}")

    keys = list(grid)
    scenarios = []
    for i, combo in enumerate(itertools.product(*(grid[k] for k in keys))):
        s = {**CLI_DEFAULTS, **base}
        for key, value in zip(keys, combo):
            if isinstance(value, dict):
                s.update(value)
            else:
                s[key] = value
        s["scenario_id"] = i
        scenarios.append(s)
    return scenarios


def prune_redundant(scenarios: List[Dict]) -> List[Dict]:
    """
    Drop scenarios that can only produce an identical backtest.

    Some settings switch off the code another setting feeds, so the second
    setting cannot change the result (verified against backtest/engine.py):

      no_gates=True       -> ema_fast / ema_slow are inert (no TrendFilter built).
                             volume_confirm still applies: it is appended to the
                             gate list whether or not no_gates is set.
      no_diversify=True   -> div_threshold / max_picks are inert.
      volume_weight=0     -> same ranking as no_volume_score=True (momentum keeps
                             weight 1.0 and the volume scorer contributes nothing).

    The first scenario of each equivalent set is kept, and scenario_id is
    renumbered so ids stay contiguous.
    """
    kept, seen = [], set()
    for s in scenarios:
        key = dict(s)
        key.pop("scenario_id", None)
        if key.get("no_gates"):
            key["ema_fast"] = key["ema_slow"] = None
        if key.get("no_diversify"):
            key["div_threshold"] = key["max_picks"] = None
        if key.get("no_volume_score") or key.get("volume_weight") == 0:
            key["no_volume_score"], key["volume_weight"] = False, 0.0
        fingerprint = tuple(sorted((k, str(v)) for k, v in key.items()))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        kept.append({**s, "scenario_id": len(kept)})

    dropped = len(scenarios) - len(kept)
    if dropped:
        logger.info("Pruned %d redundant scenario(s); %d remain.", dropped, len(kept))
    return kept


def estimate_runtime(scenarios: List[Dict], n_workers: Optional[int] = None) -> Dict[str, float]:
    """
    Rough wall-clock estimate, from ~0.14s per rebalance measured on a
    50-ticker universe (Nifty 50, 2020-2024). Scales with universe size.
    """
    per_year = {"weekly": 52, "monthly": 12, "quarterly": 4}
    seconds = 0.0
    for s in scenarios:
        years = (pd.Timestamp(s["end"]) - pd.Timestamp(s["start"])).days / 365.25
        seconds += years * per_year[s["rebalance"]] * 0.14
    n_workers = n_workers or default_workers()
    return {"scenarios": len(scenarios), "serial_minutes": seconds / 60,
            "parallel_minutes": seconds / 60 / n_workers * 1.3}  # 1.3 = contention allowance


def warm_cache(scenarios: List[Dict]) -> None:
    """
    Download price data once per distinct fetch, before any worker starts.

    Without this, parallel workers with a cold cache would all download the
    same data and race to write the same parquet file. The fetch arguments
    mirror BacktestEngine.run() exactly so the cache keys match.
    """
    from data.fetcher import Fetcher
    from data.loader import UniverseLoader

    fetches = {
        (s["universe"], s["start"], s["end"], s["lookback_days"], s["benchmark"], s["cache_dir"])
        for s in scenarios
    }
    for universe, start, end, lookback_days, benchmark, cache_dir in sorted(fetches, key=str):
        tickers = UniverseLoader(universe).get_tickers()
        fetch_start = (pd.Timestamp(start) - timedelta(days=lookback_days + 60)).strftime("%Y-%m-%d")
        fetch_end = pd.Timestamp(end).strftime("%Y-%m-%d")
        requested = list(tickers) + ([benchmark] if benchmark else [])
        logger.info("Warming cache: %s  %s → %s", universe, fetch_start, fetch_end)
        df = Fetcher(cache_dir=cache_dir).fetch(requested, start=fetch_start, end=fetch_end)
        # A cache file written before the single-ticker fix in data/fetcher.py
        # can be missing the benchmark; the engine would then skip it silently.
        if benchmark and benchmark not in set(df.columns.get_level_values(1)):
            raise RuntimeError(
                f"Benchmark {benchmark} is missing from the price data for {universe}. "
                f"Delete the matching ohlcv_{fetch_start}_{fetch_end}_*.parquet in {cache_dir} "
                f"and re-run, or set benchmark to None."
            )


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

class _MessageCounter(logging.Handler):
    """Counts log records whose message contains a given substring."""

    def __init__(self, needle: str):
        super().__init__(level=logging.WARNING)
        self.needle = needle
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        if self.needle in record.getMessage():
            self.count += 1


def run_scenario(scenario: Dict) -> Dict:
    """
    Run one backtest and return a flat row of params + metrics + diagnostics.

    Never raises: failures come back as a row with `error` set, so one bad
    configuration does not take down the whole sweep.
    """
    from backtest.engine import BacktestEngine

    root = logging.getLogger()
    root.setLevel(logging.WARNING)
    # Keep engine chatter out of the notebook; count silent scorer failures instead.
    for h in list(root.handlers):
        if not isinstance(h, _MessageCounter):
            root.removeHandler(h)
    failures = _MessageCounter("Scorer failed on slice")
    root.addHandler(failures)

    row = {k: v for k, v in scenario.items()}
    row["lookbacks"] = " ".join(str(x) for x in scenario["lookbacks"])
    row["error"] = None
    t0 = time.perf_counter()

    try:
        engine = BacktestEngine(**{k: scenario[k] for k in ENGINE_ARGS})
        result = engine.run()

        row.update(result.metrics)
        if result.bench_metrics:
            row.update({f"bench_{k}": v for k, v in result.bench_metrics.items()})

        log = result.rebalance_log
        skipped = log["skipped"].astype(bool)
        nav = result.portfolio.nav_history_df
        years = max(result.metrics.get("n_years", 0), 1e-6)

        row["n_rebalances"] = len(log)
        row["n_skipped"] = int(skipped.sum())
        row["n_empty_signals"] = int(((~skipped) & (log["n_passed"] == 0)).sum())
        row["n_scorer_failures"] = failures.count
        row["n_trades"] = len(result.portfolio.transactions_df)
        row["trades_per_year"] = round(row["n_trades"] / years, 1)
        row["avg_positions"] = round(float(nav["n_positions"].mean()), 2)
        row["avg_cash_pct"] = round(float((nav["cash"] / nav["nav"]).mean()) * 100, 2)
    except Exception as exc:  # reported per row, see docstring
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        root.removeHandler(failures)

    row["runtime_s"] = round(time.perf_counter() - t0, 1)
    return row


# ---------------------------------------------------------------------------
# Parallel driver
# ---------------------------------------------------------------------------

def default_workers() -> int:
    """All cores but one, so the machine stays usable."""
    return max(1, (os.cpu_count() or 2) - 1)


def run_sweep(scenarios: List[Dict], n_workers: Optional[int] = None) -> Iterator[Dict]:
    """
    Run scenarios in parallel, yielding each result row as soon as it finishes.
    Rows arrive in completion order, not scenario order.
    """
    n_workers = n_workers or default_workers()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(run_scenario, s) for s in scenarios]
        try:
            for fut in as_completed(futures):
                yield fut.result()
        except BaseException:
            for f in futures:
                f.cancel()
            raise


# ---------------------------------------------------------------------------
# Pareto front
# ---------------------------------------------------------------------------

def pareto_mask(df: pd.DataFrame, objectives: Dict[str, str]) -> pd.Series:
    """
    True for rows not dominated by any other row.

    objectives : {column: "max" | "min"}. Row A dominates row B if A is at
    least as good on every objective and strictly better on at least one.
    Rows with NaN in any objective are never on the front.
    """
    cols = list(objectives)
    valid = df[cols].notna().all(axis=1)
    pts = df.loc[valid, cols].to_numpy(dtype=float)
    signs = np.array([1.0 if objectives[c] == "max" else -1.0 for c in cols])
    pts = pts * signs  # now every objective is "higher is better"

    on_front = np.ones(len(pts), dtype=bool)
    for i in range(len(pts)):
        dominated = np.all(pts >= pts[i], axis=1) & np.any(pts > pts[i], axis=1)
        on_front[i] = not dominated.any()

    mask = pd.Series(False, index=df.index)
    mask.loc[valid] = on_front
    return mask
