"""Same 100 random-order journeys (first 4 frames), 5 and 10 stocks: 25% in cash, 10% stop, both. Compared with random_order.csv. Run from the project root.
Cash earns 6%. As in cash_levels.py the 25% is set when buying and may shrink while stocks rise; stocks are trimmed back above 94% of the account."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import inspect, os, pickle, time
import numpy as np, pandas as pd
import five_agents as A5, random_order as R0, random_stop20 as R2, stop_loss as SL, survivors as V, survivors_scores as Q
from research.arena.engine import Blend, StockBook
AG, DAYS, K, LF = A5.AG[:3], A5.DAYS, 10, R2.LF
VAR = {"none": (1, None), "cash 25%": (.75, None), "stop 10%": (1, .1), "both": (.75, .1)}
def job(a):
    t, F, ag, n, v = a; share, stop = VAR[v]; cap, fr, iv = 5e4, [], []; SL.ns.update(STOP=stop, MODE="order"); R2.N[0] = 0
    for s, e, day in F:
        P, sig = R0.view(day); P.sig = {"x": sig[ag]}
        r = R2.srun(Blend([(share, StockBook("x", n, sma=100, cap=3, sched="monthturn"))]), s, e, P, cap); inv = r["inv"][-1]; q = np.asarray(r["inv"]); iv.append(q[q > .01].mean())
        x = r["end_value"] - inv * r["nav"].iloc[-1] * .0017 - (10 * n if inv > .01 else 0); fr.append((x / cap, r["nav"].to_numpy() / cap)); cap = x
    return [dict(q, stops_yr=R2.N[0] / (5 * len(F)), in_stocks=np.mean(iv)) for q in R0.rows(fr, dict(trial=t, agent=ag, n=n, var=v))]
if __name__ == "__main__":
    t0 = time.time(); src = open(HERE / "five_agents.py", encoding="utf-8").read(); a, b = src.index("    t0 = time.time()"), src.index("    g = np.random.default_rng(20261226)")
    exec(inspect.cleandoc("\n" + src[a:b]), {**A5.__dict__, "Q": Q}); P = pickle.load(open(V.F, "rb")); np.save(LF, SL.lows(P)[0])
    g = np.random.default_rng(20261228); lo, hi = P.idx.searchsorted(pd.Timestamp("2007-01-01")), P.idx.searchsorted(P.idx[-1] - pd.DateOffset(years=5), side="right") - 1
    T = [[(P.idx[x], min(P.idx[x] + pd.DateOffset(years=5) - pd.Timedelta(days=1), P.idx[-1]), DAYS[w]) for x, w in zip(g.integers(lo, hi + 1, K), g.integers(0, 5, K))][:4] for _ in range(100)]
    J = [(t, T[t], ag, n, v) for t in range(100) for v in VAR if v != "none" or t < 5 for ag in AG for n in (5, 10)]
    with Pool(6, initializer=R2.init) as p: R = p.map(job, J, chunksize=2)
    for f in (Q.SF, V.F, LF): os.remove(f)
    d = pd.DataFrame(sum(R, [])); o = pd.read_csv("output/arena/random_order.csv"); o = o[o.n.isin([5, 10]) & (o.frames <= 4)]
    c = d[d["var"] == "none"].merge(o, on=["trial", "agent", "n", "frames"]); print("no-change runs equal the earlier test:", len(c), np.allclose(c.final_x, c.final_y), np.allclose(c.maxdd_x, c.maxdd_y))
    d = pd.concat([o.assign(var="none"), d[d["var"] != "none"]]); d.to_csv("output/arena/random_cash_stop.csv", index=False); pd.set_option("display.width", 230)
    for n in (5, 10):
        q = d[(d.frames == 4) & (d.n == n)]; G = q.groupby(["agent", "var"]); r = G.ret; z = q.set_index(["trial", "agent", "var"])
        x = pd.DataFrame(dict(mean=r.mean(), sd=r.std(), score=(r.mean() - .06) / r.std(), min=r.min(), max=r.max(), final_mid=G.final.median(), fall_avg=G.maxdd.mean(), fall_worst=G.maxdd.min(), low=G.low.min(), stops_yr=G.stops_yr.mean(), in_stocks=G.in_stocks.mean()))
        for nm, c in (("ret_better", "ret"), ("fall_better", "maxdd")):
            u = z[c].unstack("var"); x[nm] = pd.concat({v: (u[v] > u["none"]).groupby("agent").sum() for v in list(VAR)[1:]}).swaplevel().reindex(x.index)
        hx = z.ret.xs("Nifty 500 hold", level="agent").droplevel("var"); x["beat500"] = G.apply(lambda y: (y.set_index("trial").ret > hx).sum())
        print(f"\n{n} stocks, 4 frames"); print(x.round(3).to_string())
        for v in VAR: print(v, "came first:", z.ret.xs(v, level="var").unstack("agent")[AG].idxmax(axis=1).value_counts().to_dict())
    f = d.groupby(["n", "agent", "var"]).frame_ret; print("\nsingle frames"); print(pd.DataFrame(dict(mean=f.mean(), sd=f.std(), min=f.min(), lost=f.apply(lambda y: (y < 0).sum()))).round(3).to_string()); print(round(time.time() - t0), "s")
