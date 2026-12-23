"""
research/evaluate.py
--------------------
Robustness sweep: every (signal config x portfolio config) is simulated on

  * calendar years  (each starting from cash)            -> y<YEAR>_ex columns
  * rolling 3-year windows inside the train span, step 6m -> w3_* stats

and compared with an equal-weight buy-and-hold of the same universe over the
same window (net of the same entry cost).  "ex" = strategy CAGR - EW CAGR.

One worker task = one signal config (its candidate timeline is computed once),
then all portfolio configs x all windows run on it.  Results stream to
output/robust/<run>/part_*.parquet so a crash loses at most one batch.

Run:
    python -m research.evaluate --universe nifty50_cur --bench ^NSEI --tag main
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from research.data import load_master
from research.signals import Panels, SignalConfig, SignalEngine
from research.sim import PortConfig, ew_buy_hold, index_buy_hold, simulate

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "robust"

TRAIN_START, TRAIN_END = "2015-01-01", "2022-12-31"

# ---------------------------------------------------------------------------
# worker globals (one Panels per process)
# ---------------------------------------------------------------------------
_G: Dict = {}


def _row(idx: pd.DatetimeIndex, date: str, side: str) -> int:
    if side == "start":
        return int(idx.searchsorted(pd.Timestamp(date)))
    return int(idx.searchsorted(pd.Timestamp(date), "right") - 1)


def make_windows(idx: pd.DatetimeIndex, first_year: int = 2011,
                 train=(TRAIN_START, TRAIN_END), w_years: int = 3, step_m: int = 6):
    """Return (years, rolling) where each item is (label, start_row, end_row)."""
    last = idx[-1]
    years = []
    for y in range(first_year, last.year + 1):
        s, e = _row(idx, f"{y}-01-01", "start"), _row(idx, f"{y}-12-31", "end")
        if e - s > 100:
            years.append((f"y{y}", s, e))
    rolling = []
    st = pd.Timestamp(train[0])
    while st + pd.DateOffset(years=w_years) <= pd.Timestamp(train[1]) + pd.Timedelta(days=1):
        en = st + pd.DateOffset(years=w_years) - pd.Timedelta(days=1)
        rolling.append((f"w{st:%Y%m}", _row(idx, str(st.date()), "start"), _row(idx, str(en.date()), "end")))
        st = st + pd.DateOffset(months=step_m)
    return years, rolling


def _init(universe: str, bench: Optional[str], rfr: float, elig_path: Optional[str], fee: float):
    raw = load_master(universe)
    elig = pd.read_parquet(elig_path) if elig_path else None
    P = Panels(raw, benchmark=bench, eligibility=elig, rfr=rfr)
    years, rolling = make_windows(P.index)
    bench_rows = {}
    for lab, s, e in years + rolling:
        bench_rows[lab] = (ew_buy_hold(P, s, e, fee=fee, rfr=rfr)["cagr"],
                           index_buy_hold(P, s, e, rfr=rfr).get("cagr", np.nan))
    regimes = {"none": None}
    if P.bench is not None:
        b = P.bench
        for span in (100, 200):
            regimes[f"bench{span}"] = (b > b.ewm(span=span, adjust=False).mean()).to_numpy()
    _G.update(P=P, years=years, rolling=rolling, bench=bench_rows, regimes=regimes, rfr=rfr)


def port_grid(fees: float) -> List[Tuple[PortConfig, str]]:
    out = []
    for top_n, buf_mult, weighting, regime in itertools.product(
            (5, 10, 15), (0, 0.5, 1.0), ("drift", "equal"), ("none", "bench200")):
        out.append((PortConfig(top_n=top_n, buffer=int(round(top_n * buf_mult)),
                               weighting=weighting, fees=fees, fill="next_open",
                               on_empty="cash"), regime))
    return out


def run_signal(cfg: SignalConfig, fees: float, port_list=None) -> pd.DataFrame:
    P, years, rolling, bench, rfr = _G["P"], _G["years"], _G["rolling"], _G["bench"], _G["rfr"]
    t0 = time.perf_counter()
    se = SignalEngine(P, cfg)
    tl = se.timeline(start_row=years[0][1] - 5, max_len=35)
    t_sig = time.perf_counter() - t0
    rows = []
    for pc, rname in (port_list or port_grid(fees)):
        if rname not in _G["regimes"]:
            continue
        reg = _G["regimes"][rname]
        r = {**{f"s_{k}": (str(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
             **{f"p_{k}": v for k, v in asdict(pc).items()}, "p_regime": rname}
        exs, ex_idx = [], []
        for lab, s, e in years:
            m = simulate(P, tl, s, e, pc, regime=reg, rfr=rfr)
            ew, ix = bench[lab]
            r[f"{lab}_cagr"] = m["cagr"]
            r[f"{lab}_ex"] = m["cagr"] - ew
        w_ex, w_cagr, w_dd, w_sh, w_to, w_ix = [], [], [], [], [], []
        for lab, s, e in rolling:
            m = simulate(P, tl, s, e, pc, regime=reg, rfr=rfr)
            ew, ix = bench[lab]
            w_ex.append(m["cagr"] - ew); w_cagr.append(m["cagr"]); w_dd.append(m["max_dd"])
            w_sh.append(m["sharpe"]); w_to.append(m["turnover"]); w_ix.append(m["cagr"] - ix)
        w_ex = np.array(w_ex)
        r.update(w3_ex_med=np.median(w_ex), w3_ex_p25=np.percentile(w_ex, 25),
                 w3_ex_min=w_ex.min(), w3_ex_mean=w_ex.mean(), w3_win=(w_ex > 0).mean(),
                 w3_cagr_med=np.median(w_cagr), w3_dd_med=np.median(w_dd), w3_dd_min=np.min(w_dd),
                 w3_sharpe_med=np.median(w_sh), w3_turnover=np.median(w_to),
                 w3_exidx_med=np.median(w_ix))
        # full train span in one piece
        s, e = _row(P.index, TRAIN_START, "start"), _row(P.index, TRAIN_END, "end")
        m = simulate(P, tl, s, e, pc, regime=reg, rfr=rfr)
        r.update(train_cagr=m["cagr"], train_dd=m["max_dd"], train_sharpe=m["sharpe"],
                 train_turnover=m["turnover"], train_avgpos=m["avg_positions"],
                 train_cash=m["pct_cash_days"])
        r["t_signal"] = t_sig
        rows.append(r)
    return pd.DataFrame(rows)


def _task(cfg_dict: dict, fees: float) -> pd.DataFrame:
    cfg = SignalConfig(**cfg_dict)
    try:
        return run_signal(cfg, fees)
    except Exception as exc:  # keep the sweep alive, record failure
        return pd.DataFrame([{**{f"s_{k}": str(v) for k, v in cfg_dict.items()}, "error": repr(exc)}])


def signal_grid() -> List[SignalConfig]:
    out = []
    for lb, mode, skip, trend, minret, vw, reb in itertools.product(
            [(3, 6, 9, 12), (6, 12), (3, 6, 12), (1, 3, 6, 12), (6, 9, 12), (12,), (3, 6)],
            ["returns", "sharpe", "sortino", "voladj"],
            [0, 21],
            [(True, 50, 100), (True, 50, 200), (True, 100, 200), (False, 50, 100)],
            [True, False],
            [0.0, 0.3],
            ["weekly", "biweekly", "monthly"]):
        out.append(SignalConfig(lookbacks=lb, mode=mode, skip_days=skip,
                                use_trend_gate=trend[0], ema_fast=trend[1], ema_slow=trend[2],
                                use_minret_gate=minret, volume_weight=vw, rebalance=reb))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="nifty50_cur")
    ap.add_argument("--bench", default="^NSEI")
    ap.add_argument("--rfr", type=float, default=0.065)
    ap.add_argument("--elig", default=None)
    ap.add_argument("--fees", type=float, default=0.002)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--configs", default=None, help="json list of SignalConfig dicts")
    a = ap.parse_args()

    cfgs = ([SignalConfig(**{**d, "lookbacks": tuple(d["lookbacks"])}) for d in json.load(open(a.configs))]
            if a.configs else signal_grid())
    if a.limit:
        rng = np.random.default_rng(0)
        cfgs = [cfgs[i] for i in rng.choice(len(cfgs), a.limit, replace=False)]
    run_dir = OUT / f"{a.tag}_{a.universe}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(run_dir / "args.json", "w"), indent=1)
    print(f"{len(cfgs)} signal configs x {len(port_grid(a.fees))} port configs -> {run_dir}", flush=True)

    t0 = time.time()
    buf, part, done = [], 0, 0
    with ProcessPoolExecutor(a.workers, initializer=_init,
                             initargs=(a.universe, a.bench, a.rfr, a.elig, a.fees)) as ex:
        futs = [ex.submit(_task, asdict(c), a.fees) for c in cfgs]
        for f in as_completed(futs):
            buf.append(f.result()); done += 1
            if len(buf) >= 50 or done == len(futs):
                pd.concat(buf, ignore_index=True).to_parquet(run_dir / f"part_{part:04d}.parquet")
                part += 1; buf = []
                el = time.time() - t0
                print(f"{done}/{len(futs)}  {el/60:.1f} min  eta {el/done*(len(futs)-done)/60:.1f} min", flush=True)
    print("DONE", run_dir)


if __name__ == "__main__":
    main()
