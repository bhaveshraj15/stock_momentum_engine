"""The live strategy (Sortino score) on Nifty 50, 100 and 500 stocks, each scored within and filtered by its own index.
100 journeys of 4 random 5-year time frames from 2013 on (the first year with Nifty 50 member lists), Rs 50,000 once, after costs and tax.
Same draws for all three. Run from the project root."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import copy
import numpy as np, pandas as pd
import random_order as R0, survivors as V
from research.arena import data as D
from research.arena.engine import Blend, Panel, StockBook, run
from research.resmom import markets
from research.resmom.engine import sortino_scores
DAYS, INDEX, K = ["Mon", "Tue", "Wed", "Thu", "Fri"], {"n50": "^NSEI", "n100": "^CNX100", "n500": "^CRSLDX"}, 4
class Book(StockBook):
    def bind(self, P): super().bind(P); self.bull = P.bull(self.sma, self.which)
def views(mk):
    d = markets.load(mk); c, o, _ = D.fix_corporate_actions(d["close"], d["open"]); el = d["elig"]; T = np.arange(len(c)); s = sortino_scores(c, el)
    ok = (el & (c.notna().cumsum() >= 453) & c.notna()).to_numpy(); raw = pd.read_parquet(markets.NIFTY_PRICES)["Close"]; ix = raw[INDEX[mk]]
    sig = dict(weeks=T, elig=ok, vol=np.zeros((len(T), 1), np.float32), ind=np.array([str(d["industry"].get(x, x)) for x in c.columns]), s_x=s.to_numpy(np.float32))
    B = Panel(pd.concat({"Close": c, "Open": o}, axis=1).astype("float32"), pd.read_parquet(D.ASSETS), sig, pd.DataFrame({k: raw[v] for k, v in INDEX.items()})); out = {}
    last = pd.Series(np.arange(len(B.idx)), B.idx).groupby(B.idx.to_period("M")).max().to_numpy()
    for day in DAYS:
        r, _ = V.rows(B.idx, "weekly", day); P = copy.copy(B); P.weeks, P.elig, P.sig, P.vol, P.month_turn = r, B.elig[r], {"x": B.sig["x"][r]}, B.vol[r], np.isin(r, last); out[day] = P
    return out, ix.dropna(), el.sum(axis=1)
def market(mk):
    W, ix, cnt = views(mk); idx = W["Fri"].idx; g = np.random.default_rng(20261229); lo, hi = idx.searchsorted(pd.Timestamp("2013-01-01")), idx.searchsorted(idx[-1] - pd.DateOffset(years=5), side="right") - 1
    T = [[(idx[x], min(idx[x] + pd.DateOffset(years=5) - pd.Timedelta(days=1), idx[-1]), DAYS[w]) for x, w in zip(g.integers(lo, hi + 1, K), g.integers(0, 5, K))] for _ in range(100)]
    def go(n, s, e, day, cap):
        b = Book("x", n, sma=100, cap=3, sched="monthturn"); b.which = mk; r = run(Blend([(1, b)]), s, e, P=W[day], capital=cap); i = r["inv"][-1]
        return r["end_value"] - i * r["nav"].iloc[-1] * .0017 - (10 * n if i > .01 else 0), r["nav"]
    out, full = [], []
    for n in (5, 10):
        for t, F in enumerate(T):
            cap, fr = 5e4, []
            for s, e, day in F: x, nav = go(n, s, e, day, cap); fr.append((x / cap, nav.to_numpy() / cap)); cap = x
            out += R0.rows(fr, dict(market=mk, who="strategy", n=n, trial=t))
        for a in ("2007-01-01", "2013-01-01", "2021-01-01"):
            if a < "2013" and mk == "n50": continue
            for day in DAYS: x, nav = go(n, pd.Timestamp(a), None, day, 5e4); y = (nav.index[-1] - nav.index[0]).days / 365.25; full.append(dict(market=mk, n=n, start=a[:4], day=day, ret=(x / 5e4) ** (1 / y) - 1, fall=(nav / nav.cummax() - 1).min()))
    for t, F in enumerate(T): out += [dict(q, market=mk, who="index", n=0) for q in R0.hold(ix, t, F, 0)]
    info = f"{mk}: index from {ix.index[0].date()}; days missing since 2013: {int((~idx[idx >= '2013'].isin(ix.index)).sum())}; average members with prices 2013 {cnt['2013'].mean():.0f}, 2026 {cnt['2026'].mean():.0f}; first frame {T[0][0]}"
    return out, full, info
if __name__ == "__main__":
    with Pool(3) as p: R = p.map(market, ["n50", "n100", "n500"], chunksize=1)
    for r in R: print(r[2])
    d = pd.DataFrame(sum((r[0] for r in R), [])).drop(columns="agent", errors="ignore"); d.to_csv("output/arena/smaller_indexes.csv", index=False); q = d[d.frames == K]; pd.set_option("display.width", 200)
    G = q.groupby(["market", "n", "who"]); r = G.ret; print(pd.DataFrame(dict(mean=r.mean(), sd=r.std(), score=(r.mean() - .06) / r.std(), min=r.min(), max=r.max(), final_mid=G.final.median(), fall_avg=G.maxdd.mean(), fall_worst=G.maxdd.min())).round(3).to_string())
    z = q.pivot(index="trial", columns=["market", "n"], values="ret")
    for m in INDEX: print(m, "beat its own index in", {n: int((z[m][n] > z[m][0]).sum()) for n in (5, 10)}, "of 100")
    f = pd.DataFrame(sum((r[1] for r in R), [])); print(f.groupby(["start", "market", "n"]).agg(ret=("ret", "mean"), ret_min=("ret", "min"), ret_max=("ret", "max"), fall_worst=("fall", "min")).round(3).to_string())
