"""Cash level set by where the Nifty 50 closes against its 50/100/200-day EMAs. Run from the project root."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import numpy as np, pandas as pd
from research.arena.engine import DEV, LATER, StockBook, pain, run, panel
PER = {"all": (DEV[0], None), "dev": DEV, "later": LATER}
LAD = {"none": (0, 0, 0, 0), "yours": (0, .1, .2, .3), "steep": (0, .3, .6, 1.), "const10": (.1,)*4, "const20": (.2,)*4}

def nifty(P):
    i = pd.read_parquet("data/master/lab_index.parquet")["nifty"].dropna()
    e = pd.read_parquet("data/master/lab_assets.parquet")["Close"]["NIFTY50"].dropna()
    e = e[:i.index[0]]
    return pd.concat([e.iloc[:-1] * i.iloc[0] / e.iloc[-1], i])

def level(n):
    """0 = above all three; otherwise the deepest line it is under (1: 50, 2: 100, 3: 200)."""
    out = pd.Series(0, n.index)
    for j, s in enumerate((50, 100, 200), 1):
        out[n < n.ewm(span=s, adjust=False).mean()] = j
    return out

class Ladder:
    def __init__(self, book, cash): self.book, self.cash = book, cash
    def bind(self, P):
        self.book.bind(P)
        lv = level(nifty(P)).reindex(P.idx).ffill().fillna(0).astype(int).to_numpy()[P.weeks]
        self.f = 1 - np.array(self.cash)[lv]; self.old = 1.0; self.changes = 0
    def decide(self, k, w, navs):
        f, m = self.f[k], 1.0
        if f != self.old:                              # resize everything held, then let the book do its usual job
            m = f / self.old if self.old > 0 else 1.0
            self.old = f; self.changes += 1
        if f == 0: return {}
        w2 = {i: x * m for i, x in w.items()}
        t = self.book.decide(k, w2, f, navs[-1])
        return {i: (w2[i] if x is None and m != 1 else x) for i, x in t.items()}

def ratios(n):
    r = n.pct_change().dropna(); x = r - .06/252
    return x.mean()/r.std()*252**.5, x.mean()/np.sqrt((np.minimum(x,0)**2).mean())*252**.5

def f(a):
    kind, lad, filt, m, per, cost = a
    b = StockBook("residual", 15, sma=100 if filt else 0, cap=3, sched="monthturn") if kind == "live" else \
        StockBook("residual", m[0], sma=m[1] if filt else 0, sched=m[2])
    s = Ladder(b, LAD[lad]); r = run(s, *PER[per], cost_mult=cost); p = pain(r); sh, so = ratios(r["nav"])
    return dict(kind=kind, filter=filt, ladder=lad, per=per, cost=cost, **{k: p[k] for k in ("cagr","maxdd","worst12m","invested","trades_yr")},
                sharpe=sh, sortino=so, changes=s.changes), (r["nav"], r["inv"]) if kind=="live" and per=="all" and cost==1 else None

if __name__ == "__main__":
    J = [("live", l, x, None, p, c) for l in LAD for x in (True, False) for p in PER for c in (1., 2.)]
    J += [("similar", l, True, (n, s, o), p, 1.) for l in LAD for n in (8,10,15) for s in (100,200) for o in range(4) for p in PER]
    J += [("similar", l, False, (n, 0, o), p, 1.) for l in LAD for n in (8,10,15) for o in range(4) for p in PER]
    with Pool(9) as p: R = p.map(f, J, chunksize=5)
    d = pd.DataFrame([a for a, _ in R]); d.to_csv("output/arena/ema_ladder.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.groupby(["cost","kind","filter","per","ladder"]).median(numeric_only=True).round(3).to_string())
    P = panel(); n = nifty(P); lv = level(n).reindex(P.idx).ffill()
    L = lv[DEV[0]:]; print("share of days at each level", L.value_counts(normalize=True).round(3).to_dict())
    N = {(a["filter"], a["ladder"]): x for a, x in R if x}
    base = N[(False, "none")][0].pct_change().dropna()
    wk = pd.Series(1 - np.array(LAD["yours"])[lv.fillna(0).astype(int).to_numpy()[P.weeks]], P.idx[P.weeks]).reindex(P.idx).ffill().shift(1).reindex(base.index)
    v = (1 + wk*base + (1-wk)*.042/252).cumprod(); y = (v.index[-1]-v.index[0]).days/365.25
    print("simple check, yours replacing filter:", round(v.iloc[-1]**(1/y)-1,3), round((v/v.cummax()-1).min(),3))
    bull = pd.Series(P.bull(100), P.idx[P.weeks]).reindex(P.idx).ffill()[DEV[0]:]
    print("days live filter ON (in stocks), by Nifty level:"); print(pd.crosstab(L, bull, normalize="all").round(3))
    for k, (x, _) in N.items():
        dd = x/x.cummax()-1; print(k, "worst fall", x[:dd.idxmin()].idxmax().date(), dd.idxmin().date(), round(dd.min(),3))
    # look-ahead: levels must not change when later data is removed
    c = n[:"2015-06-30"]; assert level(c).equals(level(n)[:"2015-06-30"]); print("look-ahead ok")
    q = n["2026-12-22":]; print(pd.concat([n]+[n.ewm(span=s,adjust=False).mean() for s in (50,100,200)],axis=1).tail(1).round(0).to_string()); print(n["2020-03-23":"2020-03-25"], n["2015-08-24":"2015-08-25"])
