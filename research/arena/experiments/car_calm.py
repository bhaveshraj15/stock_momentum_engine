"""Calm mix whose stock part may only BUY stocks with CAR up 10 days in a row (Rs 50,000). Run from the project root."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import os, numpy as np, pandas as pd
from research.arena.engine import DEV, AssetBook, Blend, pain, panel, run
from research.arena.finalists import BASE, MEMBERS, build
from research.arena.tournament import CORE
from car_filter import F, PER, CarBook, streak
VAR = {"none": (-1, None), "car10": (10, None), "car10_top30": (10, 30)}
def mix(var, m, share=.7):
    n, s, o = m; b = CarBook("res_sharpe", n, sma=s, sched=o); b.need, b.limit = VAR[var]
    return Blend([(share, b), (.3, AssetBook("static", every=52, offset=o * 13, names=CORE))], vol_target=.12, brake=(.10, .5))
def f(a):
    var, share, m, per, cost = a
    r = run(mix(var, m, share), *PER[per], cost_mult=cost); p = pain(r); n = r["nav"]; x = n.pct_change().dropna() - .06/252; y = n.resample("YE").last().pct_change()
    return dict(var=var + ("" if share == .7 else f"_stocks{int(share*100)}"), m=str(m), per=per, cost=cost, cagr=p["cagr"], maxdd=p["maxdd"], sharpe=x.mean()/x.std()*252**.5,
                sortino=x.mean()/np.sqrt((np.minimum(x, 0)**2).mean())*252**.5, trades_yr=p["trades_yr"], invested=p["invested"], **({str(Y): y[y.index.year == Y].iloc[0] for Y in (2024, 2025, 2026)} if per != "dev" else {}))
if __name__ == "__main__":
    P = panel(); np.save(F, streak(P.C[:, :P.ns])[P.weeks])
    m = MEMBERS[0]; print("filter off equals saved calm mix:", np.allclose(run(mix("none", m), DEV[0], None)["nav"], run(build(BASE, *m), DEV[0], None)["nav"]))
    J = [(v, .7, m, p, c) for v in VAR for m in MEMBERS for p in PER for c in (1., 2.)] + [("none", s, m, p, 1.) for s in (.35, .5) for m in MEMBERS for p in PER]
    with Pool(8) as p: d = pd.DataFrame(p.map(f, J, chunksize=4))
    os.remove(F); d.to_csv("output/arena/car_calm.csv", index=False); pd.set_option("display.width", 220)
    print(d.groupby(["cost", "per", "var"]).median(numeric_only=True).round(3).to_string())
    q = d[d.cost == 1].pivot(index=["per", "m"], columns="var", values=["cagr", "maxdd", "sharpe"])
    for v in ("car10", "car10_top30"): print(v, "better than no filter, of 24:", {(p, c): int((q[c][v] > q[c]["none"]).loc[p].sum()) for p in PER for c in ("cagr", "maxdd", "sharpe")})
