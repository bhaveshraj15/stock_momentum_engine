"""
research/small_capital.py
-------------------------
Weekly-rebalanced momentum with a small real account: whole shares, broker
costs (% per side + flat per order), starting capital in local currency.

Markets (assumed costs, edit MARKETS to change):
  nifty : Rs 50,000, whole shares, point-in-time Nifty 50 members.
          0.17%/side (STT 0.1%, exchange/SEBI/GST/stamp ~0.02%, slippage
          0.05%) + Rs 10 per order (DP charge ~Rs 16 per sell, averaged).
          ^NSEI is a price index: 1.3%/yr is added for dividends.
  dax   : EUR 500, current DAX 40 (survivor-biased), EUR 1 per order
          (Trade Republic / Scalable style) + 0.1% spread.
          dax_whole = whole shares, dax_frac = fractional shares.
          ^GDAXI is a total-return index.

Primary yardstick here is the index ETF (what a small account would buy
instead), not the equal-weight basket.  Both are reported.

Selection protocol is the same as research/evaluate.py: score on rolling
3-year windows 2015-2022, plateau-free (grid is small), hold-out 2023-now
shown separately, plus walk-forward on calendar years (k=5 trailing).

Run:
    python -m research.small_capital --market nifty
    python -m research.small_capital --market dax_whole
    python -m research.small_capital --market dax_frac
"""
from __future__ import annotations

import argparse
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import load_master
from research.evaluate import TRAIN_END, TRAIN_START, _row, make_windows
from research.signals import Panels, SignalConfig, SignalEngine
from research.sim import PortConfig, ew_buy_hold, index_buy_hold, simulate

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "small_capital"

MARKETS = {
    "nifty": dict(universe="nifty50_pit", bench="^NSEI", rfr=0.065,
                  elig="data/master/nifty50_pit_eligibility.parquet",
                  capital=50_000.0, whole=True, fees=0.0017, fee_fixed=10.0, div_adj=0.013),
    "dax_whole": dict(universe="dax40_cur", bench="^GDAXI", rfr=0.025, elig=None,
                      capital=500.0, whole=True, fees=0.001, fee_fixed=1.0, div_adj=0.0),
    "dax_frac": dict(universe="dax40_cur", bench="^GDAXI", rfr=0.025, elig=None,
                     capital=500.0, whole=False, fees=0.001, fee_fixed=1.0, div_adj=0.0),
}

HOLDOUT_START = "2023-01-01"
_G: dict = {}


def _init(market: str):
    m = MARKETS[market]
    raw = load_master(m["universe"])
    elig = pd.read_parquet(ROOT / m["elig"]) if m["elig"] else None
    P = Panels(raw, benchmark=m["bench"], eligibility=elig, rfr=m["rfr"])
    years, rolling = make_windows(P.index, first_year=2013)
    hs, he = _row(P.index, HOLDOUT_START, "start"), len(P.index) - 1
    wins = {lab: (s, e) for lab, s, e in years + rolling}
    wins["holdout"] = (hs, he)
    wins["train"] = (_row(P.index, TRAIN_START, "start"), _row(P.index, TRAIN_END, "end"))
    bench = {}
    for lab, (s, e) in wins.items():
        yrs = (P.index[e] - P.index[s]).days / 365.25
        ix = index_buy_hold(P, s, e, rfr=m["rfr"])["cagr"]
        ix = (1 + ix) * (1 + m["div_adj"]) - 1 if yrs > 0 else ix
        bench[lab] = (ew_buy_hold(P, s, e, fee=m["fees"], rfr=m["rfr"])["cagr"], ix)
    _G.update(P=P, m=m, wins=wins, years=[y[0] for y in years],
              rolling=[r[0] for r in rolling], bench=bench)


def signal_grid():
    out = []
    for lb, mode, skip, trend, minret, vw in itertools.product(
            [(3, 6, 9, 12), (6, 12), (6, 9, 12), (12,)],
            ["returns", "sharpe"],
            [0, 21],
            [(True, 50, 100), (True, 50, 200), (False, 50, 100)],
            [True, False],
            [0.0, 0.3]):
        out.append(SignalConfig(lookbacks=lb, mode=mode, skip_days=skip,
                                use_trend_gate=trend[0], ema_fast=trend[1], ema_slow=trend[2],
                                use_minret_gate=minret, volume_weight=vw, rebalance="weekly"))
    return out


def port_grid(m):
    out = []
    for top_n, bm, w in itertools.product((3, 4, 5, 6, 8, 10), (0, 0.5, 1.0, 2.0), ("drift", "equal")):
        out.append(PortConfig(top_n=top_n, buffer=int(round(top_n * bm)), weighting=w,
                              fees=m["fees"], fill="next_open", on_empty="cash",
                              capital=m["capital"], whole_shares=m["whole"], fee_fixed=m["fee_fixed"]))
    return out


def _task(cfg_dict):
    cfg = SignalConfig(**cfg_dict)
    P, m, wins, bench = _G["P"], _G["m"], _G["wins"], _G["bench"]
    tl = SignalEngine(P, cfg).timeline(start_row=min(s for s, _ in wins.values()) - 5, max_len=35)
    rows = []
    for pc in port_grid(m):
        r = {**{f"s_{k}": (str(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
             "top_n": pc.top_n, "buffer": pc.buffer, "weighting": pc.weighting}
        w_ix, w_ew, w_c, w_dd = [], [], [], []
        for lab, (s, e) in wins.items():
            res = simulate(P, tl, s, e, pc, rfr=m["rfr"])
            ew, ix = bench[lab]
            if lab in ("holdout", "train"):
                r.update({f"{lab}_cagr": res["cagr"], f"{lab}_dd": res["max_dd"],
                          f"{lab}_ex_idx": res["cagr"] - ix, f"{lab}_ex_ew": res["cagr"] - ew,
                          f"{lab}_trades_yr": res["trades_per_year"],
                          f"{lab}_fees_pct_yr": res["fees_per_year_pct"],
                          f"{lab}_avgpos": res["avg_positions"], f"{lab}_cash": res["pct_cash_days"]})
            elif lab in _G["years"]:
                r[f"{lab}_cagr"] = res["cagr"]; r[f"{lab}_ex"] = res["cagr"] - ix
            else:
                w_ix.append(res["cagr"] - ix); w_ew.append(res["cagr"] - ew)
                w_c.append(res["cagr"]); w_dd.append(res["max_dd"])
        w_ix = np.array(w_ix)
        r.update(w3_exidx_med=np.median(w_ix), w3_exidx_p25=np.percentile(w_ix, 25),
                 w3_exidx_win=(w_ix > 0).mean(), w3_exew_med=np.median(w_ew),
                 w3_cagr_med=np.median(w_c), w3_dd_med=np.median(w_dd))
        r["score"] = 0.5 * r["w3_exidx_med"] + 0.5 * r["w3_exidx_p25"]
        rows.append(r)
    return pd.DataFrame(rows)


def walk_forward(df, years, k=5):
    out = []
    for i, y in enumerate(years):
        yi = int(y[1:])
        prev = [p for p in years if yi - k <= int(p[1:]) < yi]
        if len(prev) < k or yi < 2016:
            continue
        sc = df[[f"{p}_ex" for p in prev]]
        s = 0.5 * sc.median(axis=1) + 0.5 * sc.quantile(0.25, axis=1)
        best = s.idxmax()
        out.append((yi, df.loc[best, f"{y}_cagr"], df.loc[best, f"{y}_ex"]))
    return pd.DataFrame(out, columns=["year", "oos_cagr", "oos_ex_idx"])


def report(df, market, bench):
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    lines = []
    p = lambda *a: lines.append(" ".join(str(x) for x in a))
    m = MARKETS[market]
    p(f"== {market}: capital {m['capital']:,.0f}, whole_shares={m['whole']}, "
      f"{m['fees']*100:.2f}%/side + {m['fee_fixed']} per order, weekly rebalance ==")
    p(f"index (div-adj) CAGR train {bench['train'][1]:.3f}  holdout {bench['holdout'][1]:.3f} | "
      f"EW train {bench['train'][0]:.3f} holdout {bench['holdout'][0]:.3f}")
    p(f"configs: {len(df)}   median score {df.score.median():.4f}   share with score>0: {(df.score > 0).mean():.2%}")
    p("\nMarginal mean score by axis:")
    for ax in ["s_lookbacks", "s_mode", "s_skip_days", "s_use_trend_gate", "s_ema_slow", "s_use_minret_gate",
               "s_volume_weight", "top_n", "buffer", "weighting"]:
        p(f"  {ax:18s}", df.groupby(ax).score.mean().round(4).to_dict())
    df["bm"] = (df.buffer / df.top_n).round(1)
    p("\nScore by top_n x buffer multiple (median over signals, drift):")
    p(df[df.weighting == "drift"].pivot_table(index="top_n", columns="bm", values="score", aggfunc="median").round(4).to_string())
    p("\nTrain trades/yr and fee drag (% of NAV/yr), median by top_n x buffer:")
    p(df.pivot_table(index="top_n", columns="bm", values="train_trades_yr", aggfunc="median").round(0).to_string())
    p(df.pivot_table(index="top_n", columns="bm", values="train_fees_pct_yr", aggfunc="median").mul(100).round(2).to_string())
    cols = ["s_lookbacks", "s_mode", "s_skip_days", "s_use_trend_gate", "s_ema_slow", "s_use_minret_gate",
            "s_volume_weight", "top_n", "buffer", "weighting", "score", "w3_exidx_med", "w3_exidx_win",
            "w3_exew_med", "train_cagr", "train_dd", "train_trades_yr", "train_fees_pct_yr",
            "holdout_cagr", "holdout_ex_idx", "holdout_dd"]
    p("\nTOP 15 by train score (holdout shown, NOT used for selection):")
    p(df.sort_values("score", ascending=False)[cols].head(15).round(3).to_string())
    wf = walk_forward(df, _G["years"])
    g = lambda x: np.prod(1 + x) ** (1 / len(x)) - 1
    ix_y = np.array([bench[f"y{y}"][1] for y in wf.year])
    p(f"\nWALK-FORWARD (k=5): geo OOS {g(wf.oos_cagr):.3%} vs index {g(ix_y):.3%}  "
      f"years beaten {(wf.oos_ex_idx > 0).sum()}/{len(wf)}")
    p(wf.round(3).to_string())
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=list(MARKETS), required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs = signal_grid()
    t0 = time.perf_counter()
    parts = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.market,)) as ex:
        futs = [ex.submit(_task, asdict(c)) for c in cfgs]
        for i, f in enumerate(as_completed(futs), 1):
            parts.append(f.result())
            if i % 24 == 0:
                print(f"{i}/{len(cfgs)}  {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(OUT / f"{a.market}.parquet")
    _init(a.market)
    txt = report(df, a.market, _G["bench"])
    (OUT / f"{a.market}_report.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
