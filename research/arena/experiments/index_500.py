"""Nifty 500 instead of Nifty 50 everywhere an index is used (Rs 50,000). Run from the project root."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import numpy as np, pandas as pd
from research.arena import data as D, engine as E
from research.arena.engine import DEV, LATER, AssetBook, Blend, Panel, StockBook, pain, panel, run
from research.arena.finalists import BASE, MEMBERS, build
import ema_ladder as L
PER = {"all": (DEV[0], None), "dev": DEV, "later": LATER}
IDX = pd.read_parquet("data/master/lab_index.parquet")
n50 = L.nifty(None); n500 = IDX["n500"].dropna()
_C = {}
def pan(fund):
    if fund not in _C:
        z = np.load(D.SIG, allow_pickle=False); a = pd.read_parquet(D.ASSETS)
        if fund != "etf50":
            s = (n500 if "500" in fund else n50).copy()
            if fund.endswith("div"): s = s * 1.01 ** (np.arange(len(s)) / 250)        # assumed: 1% a year dividends after fund fee
            a = a.copy(); a[("Close", "NIFTY50")] = (s / 100).reindex(a.index); a[("Open", "NIFTY50")] = np.nan
        _C[fund] = Panel(pd.read_parquet(D.STOCKS), a, {k: z[k] for k in z.files}, IDX.assign(nifty=n50.reindex(IDX.index)))
    return _C[fund]
class Book(StockBook):
    which = "n500"
    def bind(self, P): super().bind(P); self.bull = P.bull(self.sma, self.which)
class Lad(L.Ladder):
    src = "n500"
    def bind(self, P):
        super().bind(P); s = n500 if self.src == "n500" else n50
        self.f = 1 - np.array(self.cash)[L.level(s).reindex(P.idx).ffill().fillna(0).astype(int).to_numpy()[P.weeks]]
def f(a):
    name, ix, m, per = a; P = pan("etf50")
    if name.startswith("rule") or name.startswith("similar"):
        s = Book("residual", 15, sma=100, cap=3, sched="monthturn") if name == "rule" else Book("residual", m[0], sma=m[1], sched=m[2]); s.which = {"50": "nifty", "500": "n500"}[ix]; s = Blend([(1, s)])
    elif name.startswith("ladder"):
        s = Lad(StockBook("residual", 15, sma=100 if name == "ladder_top" else 0, cap=3, sched="monthturn"), L.LAD["yours"]); s.src = {"50": "n50", "500": "n500"}[ix]
    else:
        P = pan(ix); s = build(BASE, *m) if name == "calm" else Blend([(1, AssetBook("static", every=52, names=("NIFTY50",)))])
    r = run(s, *PER[per], P=P); p = pain(r); n = r["nav"]; x = n.pct_change().dropna() - .06/252
    return dict(name=name, ix=ix, per=per, cagr=p["cagr"], maxdd=p["maxdd"], sharpe=x.mean()/x.std()*252**.5, sortino=x.mean()/np.sqrt((np.minimum(x, 0)**2).mean())*252**.5, trades_yr=p["trades_yr"], invested=p["invested"])
if __name__ == "__main__":
    J = [(n, i, None, p) for n in ("rule", "ladder_top", "ladder_only") for i in ("50", "500") for p in PER]
    J += [("similar", i, m, p) for i in ("50", "500") for m in MEMBERS for p in PER] + [("calm", i, m, p) for i in ("etf50", "50price", "500price", "500div") for m in MEMBERS for p in PER]
    J += [("hold", i, None, p) for i in ("etf50", "50price", "500price", "500div") for p in PER]
    with Pool(5) as p: d = pd.DataFrame(p.map(f, sorted(J, key=lambda j: j[0] in ("calm", "hold") and j[1]or ""), chunksize=6))
    d.to_csv("output/arena/index_500.csv", index=False); pd.set_option("display.width", 200)
    print(d.groupby(["per", "name", "ix"]).median(numeric_only=True).round(3).to_string())
    P = pan("etf50"); k = P.idx[P.weeks] >= "2007"
    print("safety rule same answer on both indexes, weeks:", round((P.bull(100, "nifty") == P.bull(100, "n500"))[k].mean(), 3))
    a, b = (L.level(s).reindex(P.idx).ffill()[P.weeks][k] for s in (n50, n500)); print("ladder same level:", round((a == b).mean(), 3)); print(n500.tail(3))
