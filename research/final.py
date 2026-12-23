"""
research/final.py
-----------------
Score a small set of named, frozen configs on contiguous periods (train span,
hold-out, full), at several cost levels, on any master universe, against
equal-weight buy-and-hold and the index.  Also saves NAV curves + a chart.

Run:  python -m research.final --universe nifty50_cur --bench ^NSEI
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import load_master
from research.signals import Panels, SignalConfig, SignalEngine
from research.sim import PortConfig, ew_buy_hold, index_buy_hold, simulate

ROOT = Path(__file__).resolve().parent.parent

# name -> (SignalConfig kwargs, PortConfig kwargs, regime)
CANDIDATES = {
    "production_default_weekly": (dict(rebalance="weekly", require_all_lookbacks=False),
                                  dict(top_n=10, buffer=0, weighting="drift"), "none"),
    "production_default_monthly": (dict(rebalance="monthly", require_all_lookbacks=False),
                                   dict(top_n=10, buffer=0, weighting="drift"), "none"),
}

PERIODS = {"train_2015_2022": ("2015-01-01", "2022-12-31"),
           "holdout_2023_now": ("2023-01-01", "2026-12-31"),
           "full_2012_now": ("2012-01-01", "2026-12-31")}


def regime_array(P, name):
    if name == "none" or P.bench is None:
        return None
    span = int(name.replace("bench", ""))
    b = P.bench
    return (b > b.ewm(span=span, adjust=False).mean()).to_numpy()


def run(universe, bench, rfr, candidates, fees_list=(0.0, 0.002, 0.003), elig=None, tag=""):
    raw = load_master(universe)
    P = Panels(raw, benchmark=bench, rfr=rfr,
               eligibility=pd.read_parquet(elig) if elig else None)
    idx = P.index
    rows, navs = [], {}
    for name, (sk, pk, reg) in candidates.items():
        sk = dict(sk)
        if "lookbacks" in sk:
            sk["lookbacks"] = tuple(sk["lookbacks"])
        se = SignalEngine(P, SignalConfig(**sk))
        tl = se.timeline(max_len=35)
        regime = regime_array(P, reg)
        for pname, (a, b) in PERIODS.items():
            s = int(idx.searchsorted(pd.Timestamp(a)))
            e = int(idx.searchsorted(pd.Timestamp(b), "right") - 1)
            ew = ew_buy_hold(P, s, e, fee=0.002, rfr=rfr, return_nav=True)
            ix = index_buy_hold(P, s, e, rfr=rfr)
            for fee in fees_list:
                m = simulate(P, tl, s, e, PortConfig(**{**pk, "fees": fee}), regime=regime,
                             rfr=rfr, return_nav=True)
                rows.append({"config": name, "period": pname, "fees": fee,
                             "cagr": m["cagr"], "max_dd": m["max_dd"], "sharpe": m["sharpe"],
                             "vol": m["vol"], "turnover": m["turnover"],
                             "avg_pos": m["avg_positions"], "cash_days": m["pct_cash_days"],
                             "ew_cagr": ew["cagr"], "ew_dd": ew["max_dd"], "ew_sharpe": ew["sharpe"],
                             "idx_cagr": ix.get("cagr", np.nan), "idx_dd": ix.get("max_dd", np.nan),
                             "ex_ew": m["cagr"] - ew["cagr"], "ex_idx": m["cagr"] - ix.get("cagr", np.nan)})
                if pname == "full_2012_now" and fee == 0.002:
                    navs[name] = pd.Series(m["nav"], index=idx[s:e + 1])
                    navs["EW buy&hold"] = pd.Series(ew["nav"], index=idx[s:e + 1])
                    if P.bench is not None:
                        bb = P.bench.iloc[s:e + 1]
                        navs[f"{bench} (price)"] = bb / bb.iloc[0]
    res = pd.DataFrame(rows)
    out = ROOT / "output" / "robust" / f"final_{tag}{universe}"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "final_metrics.csv", index=False)
    pd.DataFrame(navs).to_csv(out / "nav_full.csv")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for k, s in navs.items():
            ax.plot(s.index, s.values, label=k, lw=1.2)
        ax.set_yscale("log"); ax.legend(fontsize=8); ax.grid(alpha=.3)
        ax.set_title(f"{universe}: growth of 1 (0.2%/side costs, next-open fills)")
        fig.tight_layout(); fig.savefig(out / "nav_full.png", dpi=110)
    except Exception as exc:
        print("chart skipped:", exc)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="nifty50_cur")
    ap.add_argument("--bench", default="^NSEI")
    ap.add_argument("--rfr", type=float, default=0.065)
    ap.add_argument("--elig", default=None)
    ap.add_argument("--candidates", default=None, help="json file {name: [sig, port, regime]}")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cands = dict(CANDIDATES)
    if a.candidates:
        cands.update({k: tuple(v) for k, v in json.load(open(a.candidates)).items()})
    res = run(a.universe, a.bench, a.rfr, cands, elig=a.elig, tag=a.tag)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
