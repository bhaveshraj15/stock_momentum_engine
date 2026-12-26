"""Weekly against monthly over long periods, live settings and 6 similar ones. Run from the project root."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import numpy as np, pandas as pd
from windows import Sched, Blend, StockBook, pain, run
from research.arena.engine import panel
def f(a):
    mode, n, sma, (lab, s, e), c = a
    r = run(Blend([(1, StockBook("residual", n, sma=sma, cap=3, sched="monthturn"))]) if mode == "current" else Sched(mode, n, sma), s, e, P=panel(), cost_mult=c); p = pain(r); x = r["nav"].pct_change().dropna() - .06/252
    return dict(mode=mode, live=(n, sma) == (15, 100), per=lab, cost=c, cagr=p["cagr"], maxdd=p["maxdd"], sharpe=x.mean()/x.std()*252**.5, sortino=x.mean()/np.sqrt((np.minimum(x, 0)**2).mean())*252**.5, trades=p["trades_yr"])
if __name__ == "__main__":
    J = [(m, n, s, p, c) for m in ("current", "weekly_strict", "monthly", "monthly_safe") for n in (8, 10, 15) for s in (100, 200) for p in (("2007-26", "2007-01-01", None), ("2007-20", "2007-01-01", "2020-12-31"), ("2021-26", "2021-01-01", None)) for c in (1., 2.)]
    with Pool(3) as p: d = pd.DataFrame(p.map(f, J, chunksize=6))
    pd.set_option("display.width", 200); print(d[d.live].drop(columns="live").set_index(["cost", "per", "mode"]).sort_index().round(3).to_string()); print("middle of 6 settings"); print(d.drop(columns="live").groupby(["cost", "per", "mode"]).median().round(3).to_string())
