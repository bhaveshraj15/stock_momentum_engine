"""Every strategy family on the same account, chosen on 2007-2020 only.

    python -m research.arena.tournament singles | blends | random

A family is one idea; its members differ in number of holdings, filter length and trading week. Families are
compared by the MEDIAN member, so one lucky setting cannot win.
"""
from __future__ import annotations

import itertools
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from research.arena.engine import DEV, LATER, AssetBook, Blend, StockBook, pain, panel, run
from research.resmom.universe import ROOT

OUT = ROOT / "output" / "arena"
CORE = ("NIFTY50", "GOLD", "NASDAQ100")
ASSET_BOOKS = {"thirds": dict(table="static", names=CORE), "minvar": dict(table="minvar", k=4),
               "riskparity": dict(table="riskparity"), "rotation": dict(table="rotation"),
               "dual": dict(table="dual"), "trend_all": dict(table="trend"), "trend_core": dict(table="trend", names=CORE),
               "invvol_core": dict(table="invvol", names=CORE), "invvol_all": dict(table="invvol"),
               "invvol_trend": dict(table="invvol_trend"), "nifty": dict(table="static", names=("NIFTY50",)),
               "gold": dict(table="static", names=("GOLD",)), "nifty_gold": dict(table="static", names=("NIFTY50", "GOLD")),
               "all_equal": dict(table="static")}
CONTROLS = {"none": {}, "vol12": dict(vol_target=.12), "brake10": dict(brake=(.10, .5)),
            "both": dict(vol_target=.12, brake=(.10, .5))}


def asset_book(name, offset):
    kw = dict(ASSET_BOOKS[name])
    every = 52 if kw["table"] == "static" else 4
    return AssetBook(kw.pop("table"), every=every, offset=offset * (13 if every == 52 else 1), **kw)


def make(s):
    if s["kind"] == "stock":
        return Blend([(1, StockBook(s["score"], s["top_n"], sma=s["sma"], sched=s["off"]))], **CONTROLS[s.get("control", "none")])
    if s["kind"] == "asset":
        return Blend([(1, asset_book(s["assets"], s["off"]))], **CONTROLS[s.get("control", "none")])
    return Blend([(s["share"], StockBook(s["score"], s["top_n"], sma=s["sma"], sched=s["off"])),
                  (1 - s["share"], asset_book(s["assets"], s["off"]))], refuge=s["refuge"], **CONTROLS[s["control"]])


def one(s):
    out = dict(s)
    for lab, (a, b) in (("dev", DEV), ("later", LATER)):
        m = pain(run(make(s), a, b, tax=True))
        out.update({f"{lab}_{k}": v for k, v in m.items()})
    if s["kind"] != "blend":
        out["dev_cagr_pretax"] = pain(run(make(s), *DEV, tax=False))["cagr"]
    return out


def singles():
    J = []
    for sc in panel().sig:
        for f, smas in (("filter", (100, 200)), ("nofilter", (0,))):
            J += [dict(kind="stock", family=f"{sc}|{f}", score=sc, top_n=n, sma=m, off=o)
                  for n, m, o in itertools.product((8, 10, 15, 20), smas, range(4))]
    J += [dict(kind="asset", family=f"{a}|{c}", assets=a, off=o, control=c)
          for a, o, c in itertools.product(ASSET_BOOKS, range(4), CONTROLS)]
    return J


def blends():
    J = []
    for sc, a, sh, rf, c in itertools.product(("residual", "res_sharpe", "res_sortino", "res_lowvol"),
                                              ("thirds", "minvar", "riskparity", "rotation"), (.3, .5, .7), (False, True), CONTROLS):
        J += [dict(kind="blend", family=f"{sc}|{a}|{sh}|{'refuge' if rf else 'cash'}|{c}", score=sc, assets=a, share=sh, refuge=rf,
                   control=c, top_n=n, sma=m, off=o) for n, m, o in itertools.product((8, 10, 15), (100, 200), range(4))]
    return J


def random_one(seed):
    """Random picks with the same filter, holdings and turnover style: what luck plus the filter earn."""
    P, g = panel(), np.random.default_rng(seed)
    S = np.empty(P.elig.shape, np.float32)
    S[0] = g.standard_normal(P.ns)
    for k in range(1, len(S)):
        S[k] = .97 * S[k - 1] + (1 - .97 ** 2) ** .5 * g.standard_normal(P.ns)
    out = dict(seed=seed)
    for lab, (a, b) in (("dev", DEV), ("later", LATER)):
        out.update({f"{lab}_{k}": v for k, v in pain(run(Blend([(1, StockBook(S, 15, sma=100, sched=seed % 4))]), a, b)).items()})
    return out


def families(df):
    num = [c for c in df if c.startswith(("dev_", "later_"))]
    f = df.groupby("family")[num].median()
    f["n"] = df.groupby("family").size()
    f["dev_maxdd_worst"] = df.groupby("family").dev_maxdd.min()
    return f.sort_values("dev_U", ascending=False)


if __name__ == "__main__":
    what, t0 = sys.argv[1], time.time()
    for k in (3, 4):
        asset_book("minvar", 0).bind(panel()) if k == 4 else None
    with Pool(3 if what == "random" else 10) as p:
        jobs = list(range(200)) if what == "random" else {"singles": singles, "blends": blends}[what]()
        df = pd.DataFrame(p.map(random_one if what == "random" else one, jobs, chunksize=8))
    df.to_csv(OUT / f"{what}.csv", index=False)
    print(what, len(df), "runs", round(time.time() - t0), "s")
    if what == "random":
        print(df.quantile([.05, .5, .95]).T.round(3).to_string())
    else:
        f = families(df)
        f.to_csv(OUT / f"{what}_families.csv")
        show = ["dev_cagr", "dev_cagr_pretax", "dev_maxdd", "dev_worst12m", "dev_lose12m", "dev_U", "later_cagr", "later_maxdd", "later_U", "dev_trades_yr"]
        show = [c for c in show if c in f]
        print(f[show].head(200 if what == "singles" else 45).round(3).to_string())
