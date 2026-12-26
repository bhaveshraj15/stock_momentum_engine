"""Stop loss of X% below the buying price on every trade (Rs 50,000). Run from the project root.
order: a stop order at the broker, checked against each day's low, filled at the stop price or at the open if it opens lower.
close: checked once a day at the close, sold at the next open."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import inspect, numpy as np, pandas as pd
from research.arena import engine as E
from research.arena.engine import DEV, LATER, Blend, StockBook, pain, panel, run
from research.arena.finalists import MEMBERS
from car_filter import CarBook
PER = {"2007-26": (DEV[0], None), "2013-26": ("2013-01-01", None), "2021-26": LATER}
import own_index
_P = {}
def pan(mk):
    if mk not in _P: _P[mk] = own_index.build(mk)[0]
    return _P[mk]
src = inspect.getsource(E.steps)
new = """        for t in range(prev, r + 1):
            for i in list(sh):
                if i in flag:
                    sell(i, sh[i], P.O[t, i] if np.isfinite(P.O[t, i]) else P.C[t, i], t); continue
                if STOP is None: continue
                q = sum(l[0] for l in T.lots[i]); lvl = (1 - STOP) * sum(l[0] * l[1] for l in T.lots[i]) / q
                if MODE == "order" and np.isfinite(LOW[t, i]) and LOW[t, i] <= lvl:
                    op = P.O[t, i]; bought = T.lots[i][-1][2] == t
                    sell(i, sh[i], op if np.isfinite(op) and op < lvl and not bought else lvl, t); hit(strategy, P, i, t)
            flag = set()
            mark(t, t)
            if STOP is not None:
                for i in sh:
                    q = sum(l[0] for l in T.lots[i])
                    if MODE == "close" and P.C[t, i] <= (1 - STOP) * sum(l[0] * l[1] for l in T.lots[i]) / q: flag.add(i); hit(strategy, P, i, t)
"""
assert src.count("        mark(prev, r)\n") == 1
src = src.replace("        mark(prev, r)\n", new).replace("    plan, prev = None, a\n", "    plan, prev, flag = None, a, set()\n")
ns = E.__dict__.copy(); HITS = [0]; WAIT = 0
def hit(s, P, i, t):
    HITS[0] += 1; b = s.parts[0][1]; k = np.searchsorted(P.weeks, t); b.ok[k:k + ns["WAITW"], i] = 0
ns.update(hit=hit); exec(src, ns)
def srun(s, a, b, P, cost=1.):
    g = ns["steps"](s, a, b, True, P, cost)
    while True:
        try: next(g)
        except StopIteration as x: return x.value
class Book(CarBook):
    limit = None
    def bind(self, P): StockBook.bind(self, P); self.bull = P.bull(self.sma, self.which); self.ok = np.full(P.elig.shape, 10, np.int8)
_L = {}
def lows(P):
    """Low/close ratio from the files that have daily lows, applied to our own cleaned closes."""
    if id(P) not in _L:
        k = None
        for f in ("nifty500_long", "arena_n100"):
            r = pd.read_parquet(f"data/master/{f}.parquet"); x = (r["Low"] / r["Close"]).reindex(index=P.idx, columns=P.stock_names).astype("float32"); k = x if k is None else k.fillna(x)
        L = P.C[:, :P.ns] * k.clip(.8, 1.).to_numpy(); C = P.C[:, :P.ns]; O = P.O[:, :P.ns]
        _L[id(P)] = np.hstack([np.fmin(np.fmin(L, C), O), P.C[:, P.ns:]]), np.isfinite(k).to_numpy()
    return _L[id(P)]
def f(a):
    mk, stop, mode, wait, kind, m, per = a; P = pan(mk); ns.update(STOP=stop, MODE=mode, WAITW=wait, LOW=lows(P)[0]); HITS[0] = 0
    b = Book("residual", 15, sma=100, cap=3, sched="monthturn") if kind == "current" else Book("residual", m[0], sma=m[1], cap=3, sched=m[2]); b.which = mk
    r = srun(Blend([(1, b)]), *PER[per], P); p = pain(r); n = r["nav"]; x = n.pct_change().dropna() - .06/252
    return dict(market=mk, stop=stop or 0, mode=mode, wait=wait, kind=kind, m=str(m), per=per, cagr=p["cagr"], maxdd=p["maxdd"], sharpe=x.mean()/x.std()*252**.5, sortino=x.mean()/np.sqrt((np.minimum(x, 0)**2).mean())*252**.5,
                trades_yr=p["trades_yr"], invested=p["invested"], stops_yr=HITS[0] / (len(n) / 250))
if __name__ == "__main__":
    MK = ("n500", "n100", "n50"); LV = (.02, .03, .05, .10)
    P = pan("n500"); ns.update(STOP=None, MODE="close", WAITW=0, LOW=None)
    b = Book("residual", 15, sma=100, cap=3, sched="monthturn"); b.which = "n500"; x = srun(Blend([(1, b)]), DEV[0], None, P)["nav"]
    y = run(Blend([(1, StockBook("residual", 15, sma=100, cap=3, sched="monthturn"))]), DEV[0], None, log=True); print("no stop equals live engine:", np.allclose(x, y["nav"]))
    c = lows(P)[1]; ii = {n: i for i, n in enumerate(P.stock_names)}; q = [c[P.idx.get_loc(d), ii[n]] for d, h in y["held"].items() for n in h if n in ii]; print("held Nifty 500 stocks with a daily low on file:", round(np.mean(q), 3))
    J = []
    for mk in MK:
        J += [(mk, *s, "current", None, p) for s in [(None, "close", 0)] + [(l, o, w) for l in LV for o, w in (("order", 0), ("close", 0), ("order", 4))] for p in PER if not (mk == "n50" and p == "2007-26")]
        J += [(mk, *s, "similar", m, p) for s in [(None, "close", 0)] + [(l, "order", 0) for l in LV] for m in MEMBERS for p in ("2013-26", "2021-26")]
    with Pool(7) as p: d = pd.DataFrame(p.map(f, J, chunksize=12))
    d.to_csv("output/arena/stop_loss.csv", index=False); pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
    print(d.groupby(["kind", "per", "market", "mode", "wait", "stop"]).median(numeric_only=True).round(3).to_string())
    q = d[d.kind == "similar"].pivot(index=["market", "per", "m"], columns="stop", values=["cagr", "maxdd", "sharpe"])
    print("versions of 24 that beat no stop:"); print(pd.DataFrame({(c, l): (q[c][l] > q[c][0]).groupby(["market", "per"]).sum() for c in ("cagr", "maxdd", "sharpe") for l in LV}).to_string())
