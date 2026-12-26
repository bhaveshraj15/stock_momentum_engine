"""Current strategy that may only BUY a stock whose CAR has risen N days in a row (Rs 50,000). Run from the project root.
CAR = average close since the highest close of the past 250 days (daily highs are not stored for the Nifty 500)."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from collections import defaultdict
from multiprocessing import Pool
import os, tempfile
import numpy as np, pandas as pd
from research.arena.engine import DEV, FIXED, LATER, Blend, StockBook, pain, panel, run
PER = {"all": (DEV[0], None), "dev": DEV, "later": LATER}
F = os.path.join(tempfile.gettempdir(), "car_ok.npy")

def streak(C, H=None):
    H = C if H is None else H; T, N = C.shape; out = np.zeros((T, N), np.int16)
    for j in range(N):
        c, h = C[:, j], np.where(np.isfinite(H[:, j]), H[:, j], -np.inf)
        g = np.flatnonzero(np.isfinite(c))
        if len(g) < 260: continue
        a = np.lib.stride_tricks.sliding_window_view(h, 250).argmax(-1); t = np.arange(249, T); s = t - 249 + a
        cs = np.r_[0, np.cumsum(np.nan_to_num(c))]; car = np.full(T, np.nan); car[249:] = (cs[t + 1] - cs[s]) / (t + 1 - s)
        up = np.r_[False, car[1:] > car[:-1]] & (np.arange(T) >= g[0] + 251); i = np.arange(T)
        out[:, j] = i - np.maximum.accumulate(np.where(up, -1, i))
    return out

class CarBook(StockBook):
    """StockBook.decide with one more condition on new names."""
    need = 10
    def bind(self, P): super().bind(P); self.ok = np.load(F)
    def decide(self, k, w, share, nav, force=False):
        P = self.P; stocks = {i: x for i, x in w.items() if i < P.ns}
        if not self.bull[k]: return {}
        s = self.S[k]; ok = np.flatnonzero(P.elig[k] & np.isfinite(s)); order = ok[np.argsort(-s[ok], kind="stable")]
        rank = {int(i): r + 1 for r, i in enumerate(order[:self.ex])}
        turn = P.month_turn[k] if self.sched == "monthturn" else k % 4 == self.sched
        keep = [i for i in stocks if rank.get(i, 10 ** 9) <= (self.buf if turn else self.ex)]
        out = {i: None for i in keep}; held = sum(stocks[i] for i in keep)
        if held > share * 1.25: out = {i: stocks[i] * share / held for i in keep}; held = share
        slots = self.n - len(keep)
        if slots > 0 and share - held > .005:
            per = (share - held) / slots; cnt = defaultdict(int)
            for i in keep: cnt[P.ind[i]] += 1
            px, new = P.C[P.weeks[k]], []
            for i in map(int, order[:self.limit]):
                if len(new) >= slots: break
                if self.ok[k, i] < self.need or i in out or px[i] * 1.0127 + FIXED > per * nav or (self.cap and cnt[P.ind[i]] >= self.cap): continue
                new.append(i); cnt[P.ind[i]] += 1
            if new: out.update({i: (per if self.limit else (share - held) / len(new)) for i in new})
        return out

def f(a):
    var, kind, m, per, cost = a
    need, lim = {"none": (-1, None), "car10": (10, None), "car10_top30": (10, 30)}[var]
    kw = dict(sma=100, sched="monthturn") if kind == "current" else dict(sma=m[1], sched=m[2])
    b = CarBook("residual", 15 if kind == "current" else m[0], cap=3, **kw); b.need, b.limit = need, lim
    r = run(Blend([(1, b)]), *PER[per], cost_mult=cost); p = pain(r); n = r["nav"]; x = n.pct_change().dropna() - .06/252
    y = n.resample("YE").last().pct_change()
    return dict(var=var, kind=kind, m=str(m), per=per, cost=cost, cagr=p["cagr"], maxdd=p["maxdd"], sharpe=x.mean()/x.std()*252**.5, sortino=x.mean()/np.sqrt((np.minimum(x,0)**2).mean())*252**.5,
                trades_yr=p["trades_yr"], invested=p["invested"], worst12m=p["worst12m"], **({str(Y): y[y.index.year == Y].iloc[0] for Y in (2024, 2025, 2026)} if per != "dev" else {}))

if __name__ == "__main__":
    P = panel(); S = streak(P.C[:, :P.ns]); np.save(F, S[P.weeks])
    cut = 3000; assert (streak(P.C[:cut, :P.ns]) == S[:cut]).all(); print("look-ahead ok")
    a = [StockBook("residual", 15, sma=100, cap=3, sched="monthturn"), CarBook("residual", 15, sma=100, cap=3, sched="monthturn")]; a[1].need, a[1].limit = -1, None
    x, y = (run(Blend([(1, b)]), DEV[0], None)["nav"] for b in a); print("filter off equals live engine:", np.allclose(x, y))
    top = np.argsort(-np.where(P.elig & np.isfinite(P.sig["residual"]), P.sig["residual"], -np.inf), 1)[:, :15]; ks = [k for k, w in enumerate(P.weeks) if P.idx[w] >= pd.Timestamp("2007")]
    print("top-15 stocks passing CAR:", round(np.mean([S[P.weeks[k], top[k]] >= 10 for k in ks]), 3), "all members:", round(np.mean([(S[P.weeks[k]][P.elig[k]] >= 10).mean() for k in ks]), 3))
    mem = [(n, s, o) for n in (8, 10, 15) for s in (100, 200) for o in range(4)]
    J = [(v, "current", None, p, c) for v in ("none", "car10", "car10_top30") for p in PER for c in (1., 2.)] + [(v, "similar", m, p, 1.) for v in ("none", "car10", "car10_top30") for m in mem for p in PER]
    with Pool(6) as p: d = pd.DataFrame(p.map(f, J, chunksize=4))
    os.remove(F); d.to_csv("output/arena/car_filter.csv", index=False); pd.set_option("display.width", 220)
    print(d.groupby(["cost", "kind", "per", "var"]).median(numeric_only=True).round(3).to_string())
    q = d[(d.kind == "similar")].pivot(index=["per", "m"], columns="var", values=["cagr", "maxdd", "sharpe"])
    for v in ("car10", "car10_top30"): print(v, "better than no filter, of 24:", {(p, c): int((q[c][v] > q[c]["none"]).loc[p].sum()) for p in PER for c in ("cagr", "maxdd", "sharpe")})
