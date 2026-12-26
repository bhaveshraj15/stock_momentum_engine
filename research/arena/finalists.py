"""Try to break the chosen mix: costs, neighbours, missing assets, crash years, and bootstrap odds of loss.

    python -m research.arena.finalists
"""
from __future__ import annotations

import itertools
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

from research.arena import tournament as T
from research.arena.engine import DEV, LATER, AssetBook, Blend, StockBook, pain, run

MEMBERS = list(itertools.product((8, 10, 15), (100, 200), range(4)))
BASE = dict(score="res_sharpe", share=.7, names=T.CORE, vt=.12, brake=(.10, .5), cost=1.0, tax=True, fill=1.0, frozen=False)
FINAL = {
    "calm_mix": {}, "current_stocks": dict(frozen=True), "similar_stocks": dict(score="residual", share=1.0, vt=None, brake=None),
    "mix_25_cash": dict(vt=None, brake=None, fill=.75), "same_mix_no_vol_control": dict(vt=None, brake=None),
    "lowest_risk_mix": dict(score="res_lowvol", brake=None), "thirds": dict(share=0.0, vt=None, brake=None), "thirds_vol12": dict(share=0.0, brake=None),
    "nifty": dict(share=0.0, vt=None, brake=None, names=("NIFTY50",))}
CHECKS = {**{f"cost_x{c}": dict(cost=c) for c in (2.0, 3.0)}, **{f"vol_{int(v * 100)}": dict(vt=v) for v in (.08, .10, .15, .18)},
          **{f"share_{int(s * 100)}": dict(share=s) for s in (.4, .5, .6, .8, .9, 1.0)},
          "no_gold": dict(names=("NIFTY50", "NASDAQ100")), "no_nasdaq": dict(names=("NIFTY50", "GOLD")), "only_nifty": dict(names=("NIFTY50",)),
          "residual_score": dict(score="residual"), "res_sortino_score": dict(score="res_sortino"), "no_brake": dict(brake=None), "runner_up": dict(score="res_sortino", brake=None), "plain_momentum": dict(score="mom12"),
          "before_tax": dict(tax=False)}


def build(c, n, sma, off):
    if c["frozen"]:                                               # the live strategy until 2026-12-26: Return score, 15 stocks
        return Blend([(1, StockBook("residual", 15, sma=100, cap=3, sched="monthturn"))])
    parts = []
    if c["share"] > 0:
        parts.append((c["share"] * c["fill"], StockBook(c["score"], n, sma=sma, sched=off)))
    if c["share"] < 1:
        parts.append(((1 - c["share"]) * c["fill"], AssetBook("static", every=52, offset=off * 13, names=c["names"])))
    return Blend(parts, vol_target=c["vt"], brake=c["brake"])


def job(a):
    lab, ch, (n, sma, off), (per, (s, e)) = a
    c = {**BASE, **ch}
    r = run(build(c, n, sma, off), s, e, tax=c["tax"], cost_mult=c["cost"])
    return dict(name=lab, period=per, top_n=n, sma=sma, off=off, **pain(r)), r["nav"]


def bootstrap(R, years=5, n=4000, block=60, seed=1):
    """Same random blocks of days for every strategy (keeps crashes together); returns odds over `years`."""
    g, L = np.random.default_rng(seed), int(years * 250)
    X = R.to_numpy()
    st = g.integers(0, len(X) - block, (n, L // block + 1))
    ix = (st[:, :, None] + np.arange(block)).reshape(n, -1)[:, :L]
    out, cg = {}, {}
    for j, c in enumerate(R):
        p = np.cumprod(1 + X[ix, j], axis=1)
        dd = (p / np.maximum.accumulate(p, axis=1) - 1).min(1)
        cg[c] = p[:, -1] ** (1 / years) - 1
        out[c] = dict(cagr_p5=np.quantile(cg[c], .05), cagr_median=np.median(cg[c]), lose_money=(cg[c] < 0).mean(),
                      fall_15=(dd < -.15).mean(), fall_20=(dd < -.2).mean(), fall_30=(dd < -.3).mean(), typical_worst_fall=np.median(dd))
    o = pd.DataFrame(out).T
    for c in ("thirds", "current_stocks"):
        o[f"beats_{c}"] = [(cg[k] > cg[c]).mean() for k in R]
    return o


if __name__ == "__main__":
    P = {"dev": DEV, "later": LATER, "since2013": ("2013-01-01", None)}
    J = [(k, v, m, p) for k, v in {**FINAL, **CHECKS}.items() for m in MEMBERS for p in P.items()]
    J += [(k, v, m, ("all", (DEV[0], None))) for k, v in FINAL.items() for m in MEMBERS]
    with Pool(10) as p:
        res = p.map(job, J, chunksize=12)
    df = pd.DataFrame([r for r, _ in res])
    df.to_csv(T.OUT / "finalists.csv", index=False)
    m = df.groupby(["name", "period"]).median(numeric_only=True)[["cagr", "maxdd", "worst12m", "lose12m", "U", "under_yrs", "trades_yr", "invested"]]
    order = list(FINAL) + list(CHECKS)
    pd.set_option("display.width", 220)
    print(m.unstack()[["cagr", "maxdd", "U"]].loc[order].round(3).to_string())
    print(m.xs("all", level=1).loc[list(FINAL)].round(3).to_string())
    # average over the 24 family members = what a typical member did each day
    R = pd.DataFrame({k: pd.concat([n.pct_change() for (r, n) in res if r["name"] == k and r["period"] == "all"], axis=1).mean(axis=1)
                      for k in FINAL}).dropna()
    N = {k: [n for (r, n) in res if r["name"] == k and r["period"] == "all"] for k in FINAL}
    Y = pd.DataFrame({k: pd.concat([(x.resample("YE").last() / x.resample("YE").first() - 1) for x in v], axis=1).median(axis=1) for k, v in N.items()})
    Y.index = Y.index.year
    print(Y.round(3).to_string())
    Y.to_csv(T.OUT / "years.csv")
    b = {lab: bootstrap(r) for lab, r in (("2007-26", R), ("2013-26", R["2013":]))}
    for lab, o in b.items():
        print(lab); print(o.round(3).to_string())
        o.to_csv(T.OUT / f"odds_{lab}.csv")
    # one concrete member (15 stocks, 100-day filter, week 0) for the charts
    pd.DataFrame({k: next(n for (r, n) in res if r["name"] == k and r["period"] == "all" and (r["top_n"], r["sma"], r["off"]) == (15, 100, 0))
                  for k in FINAL}).to_parquet(T.OUT / "final_navs.parquet")
