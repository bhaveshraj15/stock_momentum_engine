"""Same 100 random-order journeys as random_order.py, 5 and 10 stocks, now with a 20% stop loss below the buying price. Run from the project root.
order: stop order at the broker, checked on each day's low. close: checked at the close, sold at the next open. A stopped stock can be bought again at the next weekly check."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import inspect, os, pickle, time
import numpy as np, pandas as pd
import five_agents as A5, random_order as R0, stop_loss as SL, survivors as V, survivors_scores as Q
from research.arena.engine import Blend, StockBook
AG, DAYS, K, LF = A5.AG[:3], A5.DAYS, 10, V.F + ".low.npy"
N = [0]
def init(): A5.init(); SL.ns.update(LOW=np.load(LF, mmap_mode="r"), WAITW=0, hit=lambda *a: N.__setitem__(0, N[0] + 1))
def srun(s, a, b, P, cap):
    g = SL.ns["steps"](s, a, b, True, P, 1., capital=cap)
    while True:
        try: next(g)
        except StopIteration as x: return x.value
def job(a):
    t, F, ag, n, stop, mode = a; cap, fr = 5e4, []; SL.ns.update(STOP=stop, MODE=mode); N[0] = 0
    for s, e, day in F:
        P, sig = R0.view(day); P.sig = {"x": sig[ag]}
        r = srun(Blend([(1, StockBook("x", n, sma=100, cap=3, sched="monthturn"))]), s, e, P, cap); inv = r["inv"][-1]
        x = r["end_value"] - inv * r["nav"].iloc[-1] * .0017 - (10 * n if inv > .01 else 0); fr.append((x / cap, r["nav"].to_numpy() / cap)); cap = x
    return [dict(q, stops_yr=N[0] / (5 * len(F))) for q in R0.rows(fr, dict(trial=t, agent=ag, n=n, stop=mode if stop else "none"))]
if __name__ == "__main__":
    NT = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    t0 = time.time(); src = open(HERE / "five_agents.py", encoding="utf-8").read(); a, b = src.index("    t0 = time.time()"), src.index("    g = np.random.default_rng(20261226)")
    exec(inspect.cleandoc("\n" + src[a:b]), {**A5.__dict__, "Q": Q}); P = pickle.load(open(V.F, "rb")); L, have = SL.lows(P); np.save(LF, L)
    g = np.random.default_rng(20261228); lo, hi = P.idx.searchsorted(pd.Timestamp("2007-01-01")), P.idx.searchsorted(P.idx[-1] - pd.DateOffset(years=5), side="right") - 1
    T = [[(P.idx[x], min(P.idx[x] + pd.DateOffset(years=5) - pd.Timedelta(days=1), P.idx[-1]), DAYS[w]) for x, w in zip(g.integers(lo, hi + 1, K), g.integers(0, 5, K))] for _ in range(100)]
    J = [(t, T[t], ag, n, .2, "order") for t in range(NT) for ag in AG for n in (5, 10)]
    J += [(t, T[t][:4], ag, n, .2, "close") for t in range(min(NT, 100)) for ag in AG for n in (5, 10)]
    J += [(t, T[t][:4], ag, n, None, "close") for t in range(2) for ag in AG for n in (5, 10)]
    t1 = time.time()
    with Pool(6, initializer=init) as p: R = p.map(job, J, chunksize=2)
    print("runs", round(time.time() - t1), "s")
    for f in (Q.SF, V.F, LF): os.remove(f)
    d = pd.DataFrame(sum(R, [])); o = pd.read_csv("output/arena/random_order.csv"); o = o[o.n.isin([5, 10]) & (o.trial < NT)]
    c = d[d.stop == "none"].merge(o, on=["trial", "agent", "n", "frames"]); print("no-stop runs equal the earlier test:", len(c), np.allclose(c.final_x, c.final_y), np.allclose(c.maxdd_x, c.maxdd_y))
    d = pd.concat([o.assign(stop="none", stops_yr=0), d[d.stop != "none"]]); d.to_csv("output/arena/random_stop20.csv", index=False) if NT == 100 else None
    pd.set_option("display.width", 230); ix = d[(d.agent == "Nifty 500 hold")]
    for k in (4, 10):
        for n in (5, 10):
            q = d[(d.frames == k) & (d.n == n)]; G = q.groupby(["agent", "stop"]); r = G.ret; z = q.set_index(["trial", "agent", "stop"]); h = ix[(ix.frames == k) & (ix.n == n)].set_index("trial").ret
            w = z.ret.unstack("stop"); f = z.maxdd.unstack("stop"); S = [s for s in ("order", "close") if s in w]
            print(f"\nafter {k} frames, {n} stocks"); x = pd.DataFrame(dict(mean=r.mean(), sd=r.std(), score=(r.mean() - .06) / r.std(), min=r.min(), max=r.max(), final_mid=G.final.median(), fall_avg=G.maxdd.mean(), fall_worst=G.maxdd.min(), low=G.low.min(), stops_yr=G.stops_yr.mean(), beat500=G.apply(lambda y: (y.set_index("trial").ret > h).sum())))
            for s in S:
                for nm, u in (("ret_better", w), ("fall_better", f)): x.loc[pd.IndexSlice[:, s], nm] = [(u[s] > u["none"]).groupby("agent").sum()[a] for a in x.loc[pd.IndexSlice[:, s], :].index.get_level_values(0)]
            print(x.round(3).to_string())
            v = w["order"].unstack("agent")[AG]; print("came first with the stop:", v.idxmax(axis=1).value_counts().to_dict())
    print("\nsingle frames"); f = d[d.stop != "close"].groupby(["n", "agent", "stop"]).frame_ret; print(pd.DataFrame(dict(mean=f.mean(), sd=f.std(), score=(f.mean() - .06) / f.std(), min=f.min(), max=f.max(), lost=f.apply(lambda y: (y < 0).sum()))).round(3).to_string())
    print(round(time.time() - t0), "s")
