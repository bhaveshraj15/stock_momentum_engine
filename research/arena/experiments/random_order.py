"""Rs 50,000 once, carried through 10 randomly drawn 5-year time frames in random order (100 journeys). Same draws for all. Run from the project root."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import inspect, os, pickle, time
import numpy as np, pandas as pd
import five_agents as A5, survivors as V, survivors_scores as Q
from research.arena.engine import Blend, StockBook, run
AG, DAYS, K = A5.AG[:3], A5.DAYS, 10
def rows(fr, key):
    """fr: list of (end value / start value, nav / start value) in journey order."""
    out, cap, peak, dd, low = [], 5e4, 5e4, 0., 5e4
    for i, (g, nav) in enumerate(fr, 1):
        v = cap * nav; pk = np.maximum(np.maximum.accumulate(v), peak); dd = min(dd, (v / pk - 1).min()); peak = pk[-1]; low = min(low, v.min()); cap *= g
        out.append(dict(**key, frames=i, final=cap, ret=(cap / 5e4) ** (1 / (5 * i)) - 1, maxdd=dd, low=low, frame_ret=g ** .2 - 1))
    return out
_W = {}
def view(day):
    """One table per check day, built once per worker (rebuilding them for every time frame filled the memory)."""
    if day not in _W: P, _ = V.view(("weekly", day)); _W[day] = P, {ag: A5.S[ag][P.weeks] for ag in AG}
    return _W[day]
def job(a):
    t, F, ag, n = a; cap, fr = 5e4, []
    for s, e, day in F:
        P, sig = view(day); P.sig = {"x": sig[ag]}
        r = run(Blend([(1, StockBook("x", n, sma=100, cap=3, sched="monthturn"))]), s, e, P=P, capital=cap); inv = r["inv"][-1]
        x = r["end_value"] - inv * r["nav"].iloc[-1] * .0017 - (10 * n if inv > .01 else 0); fr.append((x / cap, r["nav"].to_numpy() / cap)); cap = x
    return rows(fr, dict(trial=t, agent=ag, n=n))
def hold(ix, t, F, n):
    cap, fr = 5e4, []
    for s, e, _ in F:
        x = ix[s:e].to_numpy(); q = cap * .999 / x[0]; v = q * x[-1] * .999; v -= max(v - cap - 125000, 0) * .125; fr.append((v / cap, q * x / cap)); cap = v
    return rows(fr, dict(trial=t, agent="Nifty 500 hold", n=n))
if __name__ == "__main__":
    t0 = time.time(); src = open(HERE / "five_agents.py", encoding="utf-8").read(); a, b = src.index("    t0 = time.time()"), src.index("    g = np.random.default_rng(20261226)")
    exec(inspect.cleandoc("\n" + src[a:b]), {**A5.__dict__, "Q": Q}); P = pickle.load(open(V.F, "rb")); ix = P.index["n500"].dropna()
    g = np.random.default_rng(20261228); lo, hi = P.idx.searchsorted(pd.Timestamp("2007-01-01")), P.idx.searchsorted(P.idx[-1] - pd.DateOffset(years=5), side="right") - 1
    T = [[(P.idx[x], min(P.idx[x] + pd.DateOffset(years=5) - pd.Timedelta(days=1), P.idx[-1]), DAYS[w]) for x, w in zip(g.integers(lo, hi + 1, K), g.integers(0, 5, K))] for _ in range(100)]
    with Pool(5, initializer=A5.init) as p: R = p.map(job, [(t, F, ag, n) for t, F in enumerate(T) for ag in AG for n in (5, 10, 15)], chunksize=5)
    os.remove(Q.SF); os.remove(V.F); R += [hold(ix, t, F, n) for t, F in enumerate(T) for n in (5, 10, 15)]
    d = pd.DataFrame(sum(R, [])); d.to_csv("output/arena/random_order.csv", index=False); pd.set_option("display.width", 230); o = AG + ["Nifty 500 hold"]
    print("example journey:", [(str(s.date()), str(e.date()), w) for s, e, w in T[0]])
    for k in (4, 10):
        for n in (5, 10, 15):
            q = d[(d.frames == k) & (d.n == n)]; r = q.pivot(index="trial", columns="agent", values="ret"); G = q.groupby("agent"); print("\nafter", k, "time frames,", n, "stocks")
            print(pd.DataFrame(dict(mean=r.mean(), sd=r.std(), score=(r.mean() - .06) / r.std(), min=r.min(), max=r.max(), final_mid=G.final.median(), final_min=G.final.min(), final_max=G.final.max(), fall_avg=G.maxdd.mean(), fall_worst=G.maxdd.min(), low=G.low.min(), firsts=r[AG].idxmax(axis=1).value_counts(), beat500=r.gt(r["Nifty 500 hold"], axis=0).sum())).reindex(o).round(3).to_string())
    print("\nall 1000 single time frames"); f = d.groupby(["n", "agent"]).frame_ret; print(pd.DataFrame(dict(mean=f.mean(), sd=f.std(), score=(f.mean() - .06) / f.std(), min=f.min(), max=f.max(), lost=f.apply(lambda x: (x < 0).sum()))).round(3).to_string())
    z = d[d.frames == 4].pivot(index=["trial"], columns=["agent", "n"], values="ret"); print("best of all nine, after 4:", z[AG].idxmax(axis=1).value_counts().to_dict()); print(round(time.time() - t0), "s")
