"""Which universe and settings for residual momentum? Honest point-in-time study.

    python -m research.resmom.study grid      # dev-period grid (2007-2020; Nifty 50 from 2013)
    python -m research.resmom.study holdout   # chosen configs, run once on 2021-now

Choice rule (dev only): per universe, among configs whose dev worst drop is no deeper than
MAX_DD, the one whose neighbourhood (configs differing in one setting) has the best median
robust score; ties -> fewer trades.
Baselines: equal-weight of the index members (monthly, no costs) and the index itself.
Output: output/resmom/
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from research.resmom.engine import Config, backtest, metrics, residual_scores, plain_scores
from research.resmom.universe import ROOT, eligibility, snapshots

OUT = ROOT / "output" / "resmom"
PRICES = ROOT / "data" / "master" / "resmom_prices.parquet"
DEV_END, HOLD_START = "2020-12-31", "2021-01-01"
MAX_DD = -0.35          # chosen config must have a dev worst drop no deeper than this
START = {"n50": "2013-01-01", "n100": "2007-01-01", "n500": "2007-01-01"}
INDEX = {"n50": "^NSEI", "n100": "^CNX100", "n500": "^CRSLDX"}

_G = {}


def industries() -> dict:
    ind = {}
    for kind in ("n500", "n100", "next50"):
        for f in sorted((ROOT / "data/universe_history/snapshots").glob(f"{kind}_*.csv")):
            df = pd.read_csv(f)
            if "Industry" not in df.columns:
                continue
            from research.resmom.universe import current_symbol
            for s, i in zip(df.Symbol.astype(str), df.Industry.astype(str)):
                ind[current_symbol(s) + ".NS"] = i.strip().upper()
    return ind


def load(universe: str):
    if universe in _G:
        return _G[universe]
    raw = pd.read_parquet(PRICES)
    close, open_ = raw["Close"], raw["Open"]
    stocks = [c for c in close.columns if not c.startswith("^")]
    el = eligibility(universe, close.index, stocks)
    el = el & close[stocks].notna()
    keep = el.any()[lambda x: x].index
    d = dict(close=close[keep], open=open_[keep], elig=el[keep],
             index=close[INDEX[universe]] if INDEX[universe] in close else close["^NSEI"],
             industry=industries())
    d["score_residual"] = residual_scores(d["close"], d["elig"])[0]
    d["score_plain"] = plain_scores(d["close"])
    _G[universe] = d
    return d


def run_one(args):
    universe, cfg_d, start, end = args
    d = load(universe)
    cfg = Config(**cfg_d)
    res = backtest(d["close"], d["open"], d["elig"], cfg, start=start, end=end,
                   score=d[f"score_{cfg.signal}"], mkt_index=d["index"], industry=d["industry"])
    m = metrics(res.nav, res.trades, res.invested)
    return {"universe": universe, **cfg_d, **m}, res.nav


def grid():
    g = []
    for sig, top, buf, sma, cap in itertools.product(["residual", "plain"], [8, 10, 12, 15],
                                                     [2, 3], [0, 100, 200], [0, 3]):
        g.append(dict(signal=sig, top_n=top, buffer=top * buf, exit_rank=top * 4, sma=sma, max_per_industry=cap))
    return g


def equal_weight(universe: str, start, end=None) -> pd.Series:
    d = load(universe)
    c = d["close"]
    r = c.pct_change(fill_method=None).clip(-0.5, 1.0)
    m = d["elig"].shift(1).fillna(False)     # members as of the previous day
    ew = r.where(m).mean(axis=1).fillna(0)
    nav = (1 + ew).cumprod()
    nav = nav[nav.index >= start]
    if end:
        nav = nav[nav.index <= end]
    return nav / nav.iloc[0]


def neighbours(df: pd.DataFrame, keys) -> pd.Series:
    out = []
    for _, row in df.iterrows():
        mask = pd.Series(False, index=df.index)
        for k in keys:
            other = [x for x in keys if x != k]
            mask |= (df[other] == row[other]).all(axis=1)
        out.append(df.loc[mask, "robust"].median())
    return pd.Series(out, index=df.index)


def do_grid():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(u, c, START[u], DEV_END) for u in ("n50", "n100", "n500") for c in grid()]
    with Pool(min(12, os.cpu_count() or 4)) as p:
        rows = [r for r, _ in p.imap_unordered(run_one, jobs, chunksize=4)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dev_grid.csv", index=False)
    keys = ["signal", "top_n", "buffer", "sma", "max_per_industry"]
    pick = {}
    lines = []
    for u, g in df.groupby("universe"):
        g = g.copy()
        g["plateau"] = neighbours(g, keys)
        ew = metrics(equal_weight(u, START[u], DEV_END))
        ok = g[g.maxdd >= MAX_DD]                      # the user's limit: no 2008-style -60..-77% falls
        best = (ok if len(ok) else g).sort_values(["plateau", "trades_yr"], ascending=[False, True]).iloc[0]
        pick[u] = {k: (int(best[k]) if k != "signal" else best[k]) for k in keys}
        pick[u]["exit_rank"] = int(best["top_n"]) * 4
        lines.append(f"\n=== {u} dev {START[u]}..{DEV_END}  equal-weight members: CAGR {ew['cagr']:.1%} "
                     f"maxDD {ew['maxdd']:.1%} robust {ew['robust']:.3f}")
        for sig in ("residual", "plain"):
            s = g[g.signal == sig]
            lines.append(f"  {sig:8s} median CAGR {s.cagr.median():.1%}  median maxDD {s.maxdd.median():.1%}  "
                         f"median robust {s.robust.median():.3f}  best robust {s.robust.max():.3f}")
        for sma in (0, 100, 200):
            s = g[(g.signal == 'residual') & (g.sma == sma)]
            lines.append(f"  residual sma={sma:3d}: median CAGR {s.cagr.median():.1%} maxDD {s.maxdd.median():.1%} "
                         f"robust {s.robust.median():.3f}")
        top = g.sort_values("plateau", ascending=False).head(8)
        lines.append(top[keys + ["cagr", "maxdd", "sharpe", "robust", "plateau", "trades_yr", "invested"]]
                     .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        lines.append(f"  CHOSEN: {pick[u]}")
    txt = "\n".join(lines)
    print(txt)
    (OUT / "dev_report.txt").write_text(txt, encoding="utf-8")
    (OUT / "chosen.json").write_text(json.dumps(pick, indent=1), encoding="utf-8")


def do_holdout():
    os.environ["RESMOM_HOLDOUT"] = "1"
    pick = json.loads((OUT / "chosen.json").read_text())
    rows, navs = [], {}
    for u, c in pick.items():
        for lab, (a, b) in {"dev": (START[u], DEV_END), "hold": (HOLD_START, None)}.items():
            r, nav = run_one((u, c, a, b))
            ew = equal_weight(u, a, b)
            idx = load(u)["index"].dropna()
            idx = idx[(idx.index >= a) & ((idx.index <= b) if b else True)]
            rows.append({"universe": u, "period": lab, **{k: r[k] for k in ("cagr", "maxdd", "sharpe", "worst_year",
                                                                            "trades_yr", "invested")},
                         "ew_cagr": metrics(ew)["cagr"], "ew_maxdd": metrics(ew)["maxdd"],
                         "index_cagr": metrics(idx)["cagr"] if len(idx) > 300 else np.nan,
                         "index_maxdd": metrics(idx)["maxdd"] if len(idx) > 300 else np.nan})
            navs[f"{u}_{lab}"] = nav
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "holdout.csv", index=False)
    pd.DataFrame(navs).to_parquet(OUT / "holdout_navs.parquet")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    {"grid": do_grid, "holdout": do_holdout}[sys.argv[1]]()
