"""The same agents on real history (for the viewer), plus two fairness checks on the chosen mix.

    python -m research.arena.history
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd

from research.arena import finalists as F
from research.arena import market, tournament as T
from research.arena.engine import DEV, LATER, AssetBook, Blend, StockBook, pain, panel, run


def agent(name):
    P = panel()
    if name == "random_picker":
        g = np.random.default_rng(7)
        S = np.empty(P.elig.shape, np.float32)
        S[0] = g.standard_normal(P.ns)
        for k in range(1, len(S)):
            S[k] = .97 * S[k - 1] + .243 * g.standard_normal(P.ns)
        P.sig["random"] = S
    r = run(market.agents()[name], DEV[0], None)
    return name, r["nav"], pain(r)


def cash_check(a):
    f, (n, sma, off), (per, (s, e)) = a
    b = Blend([(.7 * f, StockBook("res_sharpe", n, sma=sma, sched=off)),
               (.3 * f, AssetBook("static", every=52, offset=off * 13, names=T.CORE))])
    return dict(plan=f"always {1 - f:.0%} cash, no risk controls", period=per, **pain(run(b, s, e)))


def odds(a):
    k, w = a
    m = F.MEMBERS[w]
    R = pd.DataFrame({n: F.job((n, F.FINAL[n], m, ("all", (DEV[0], None))))[1].pct_change() for n in F.FINAL}).dropna()
    return F.bootstrap(R if k == "2007-26" else R["2013":], n=1500, seed=w).assign(period=k)


if __name__ == "__main__":
    per = {"dev": DEV, "later": LATER}
    with Pool(8) as p:
        h = p.map_async(agent, list(market.agents()), chunksize=1)
        c = p.map_async(cash_check, [(f, m, x) for f in (.8, .7, .6, .5) for m in F.MEMBERS for x in per.items()], chunksize=8)
        o = p.map_async(odds, [(k, w) for k in ("2007-26", "2013-26") for w in range(0, 24, 3)], chunksize=1)
        h, c, o = h.get(), pd.DataFrame(c.get()), pd.concat(o.get())
    pd.DataFrame({n: v for n, v, _ in h}).to_parquet(T.OUT / "history_navs.parquet")
    s = pd.DataFrame({n: m for n, _, m in h}).T
    s.to_csv(T.OUT / "history_agents.csv")
    print(s[["cagr", "maxdd", "worst12m", "lose12m", "U", "trades_yr"]].astype(float).round(3).to_string())
    print(c.groupby(["plan", "period"])[["cagr", "maxdd", "U"]].median().unstack().round(3).to_string())
    o = o.groupby(["period", o.index]).mean(numeric_only=True)
    o.to_csv(T.OUT / "odds_members.csv")
    print(o.round(3).to_string())
