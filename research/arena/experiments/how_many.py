"""The 15-stock weekly strategy with fewer stocks, Rs 50,000 and 75,000. Same windows, days, costs and tax as survivors.py; keep limits scale with the count (2x and 4x)."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import os, pickle, time
import numpy as np, pandas as pd
import survivors as V
from research.arena.engine import Blend, StockBook, pain, run
VAR = [("weekly", d) for d in ("Mon", "Tue", "Wed", "Thu", "Fri")] + [("monthly", n) for n in (5, 10, 15, "last")]
class Monthly(V.Monthly):
    def __init__(self, act, n): super().__init__(act); self.b = StockBook("residual", n, sma=100, cap=3, sched="monthturn"); self.b.ex = self.b.buf
def job(a):
    v, n, cap, (k, s, e) = a; P, act = V.view(v)
    r = run(Blend([(1, StockBook("residual", n, sma=100, cap=3, sched="monthturn"))]) if v[0] == "weekly" else Monthly(act, n), s, e, P=P, capital=cap); p = pain(r)
    return dict(kind=v[0], day=str(v[1]), n=n, cap=int(cap), win=k, start=str(s.date()), ret=p["cagr"], maxdd=p["maxdd"], trades=p["trades_yr"])
if __name__ == "__main__":
    t0 = time.time(); P = V.base(); P.names = list(P.names); pickle.dump(P, open(V.F, "wb"))
    J = sorted([(v, n, c, w) for v in VAR for n in (3, 5, 8, 10, 12, 15) for c in (5e4, 7.5e4) for w in V.W], key=lambda j: str(j[0]))
    with Pool(7, initializer=V.init) as p: d = pd.DataFrame(p.map(job, J, chunksize=40))
    os.remove(V.F); d.to_csv("output/arena/how_many.csv", index=False); pd.set_option("display.width", 200)
    for w in ("3y", "5y"): print(w, "days pooled"); print(d[d.win == w].groupby(["kind", "cap", "n"]).apply(V.stats).round(3).to_string())
    f = d[d.win == "full"].groupby(["kind", "cap", "n"]); print(pd.concat([f.ret.mean(), f.maxdd.mean(), f.maxdd.min().rename("maxdd_worst_day")], axis=1).round(3).to_string())
    print(d[(d.win == "full") & (d.day == "Fri")].set_index(["cap", "n"])[["ret", "maxdd", "trades"]].round(3).to_string()); print(round(time.time() - t0), "s")
