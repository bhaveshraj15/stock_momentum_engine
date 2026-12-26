"""Rs 50,000 once; every later 5-year time frame starts with what the last one ended with (all sold, costs and tax paid). Run from the project root."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import inspect, os, tempfile, time
import numpy as np, pandas as pd
import five_agents as A5, survivors as V, survivors_scores as Q
from research.arena.engine import Blend, StockBook, run
AG, DAYS = A5.AG, A5.DAYS; YR = pd.DateOffset(years=5); DAY = pd.Timedelta(days=1)
def frames(s, k, last): return [(s + pd.DateOffset(years=5 * i), min(s + pd.DateOffset(years=5 * (i + 1)) - DAY, last)) for i in range(k)]
def summary(navs, caps, key):
    n = pd.concat(navs); y = (n.index[-1] - n.index[0]).days / 365.25; f = [b / a for a, b in zip(caps, caps[1:])]
    return dict(**key, **{f"end{i+1}": v for i, v in enumerate(caps[1:])}, final=caps[-1], ret=(caps[-1] / 5e4) ** (1 / y) - 1, maxdd=(n / n.cummax() - 1).min(), low=n.min(), worst_frame=min(f) ** .2 - 1)
def job(a):
    kind, t, s, k, day, ag, n = a; P, _ = V.view(("weekly", day)); P.sig = {"x": A5.S[ag][P.weeks]}; caps, navs = [5e4], []
    for b, e in frames(s, k, P.idx[-1]):
        r = run(Blend([(1, StockBook("x", n, sma=100, cap=3, sched="monthturn"))]), b, e, P=P, capital=caps[-1]); inv = r["inv"][-1]
        caps.append(r["end_value"] - inv * r["nav"].iloc[-1] * .0017 - (10 * n if inv > .01 else 0)); navs.append(r["nav"])
    return summary(navs, caps, dict(kind=kind, trial=t, start=str(s.date()), day=day, agent=ag, n=n))
def hold(ix, a):
    kind, t, s, k, day, n = a; caps, navs = [5e4], []
    for b, e in frames(s, k, ix.index[-1]):
        x = ix[b:e]; q = caps[-1] * .999 / x.iloc[0]; v = q * x.iloc[-1] * .999; caps.append(v - max(v - caps[-1] - 125000, 0) * .125); navs.append(q * x)
    return summary(navs, caps, dict(kind=kind, trial=t, start=str(s.date()), day=day, agent="Nifty 500 hold", n=n))
if __name__ == "__main__":
    t0 = time.time(); src = open(HERE / "five_agents.py", encoding="utf-8").read(); a, b = src.index("    t0 = time.time()"), src.index("    g = np.random.default_rng(20261226)")
    exec(inspect.cleandoc("\n" + src[a:b]), {**A5.__dict__, "Q": Q}); import pickle; P = pickle.load(open(V.F, "rb")); ix = P.index["n500"].dropna()          # same scores as five_agents.py
    g = np.random.default_rng(20261227); lo, hi = P.idx.searchsorted(pd.Timestamp("2007-01-01")), P.idx.searchsorted(P.idx[-1] - pd.DateOffset(years=15), side="right") - 1
    C = [("full", i, pd.Timestamp("2007-01-01"), 4, d) for i, d in enumerate(DAYS)] + [("random", i, P.idx[x], 3, DAYS[w]) for i, (x, w) in enumerate(zip(g.integers(lo, hi + 1, 100), g.integers(0, 5, 100)))]
    J = sorted([(*c, ag, n) for c in C for ag in AG for n in (10, 15)], key=lambda j: j[4])
    with Pool(7, initializer=A5.init) as p: R = p.map(job, J, chunksize=10)
    os.remove(Q.SF); os.remove(V.F); d = pd.DataFrame(R + [hold(ix, (*c, n)) for c in C for n in (10, 15)]); d.to_csv("output/arena/carry_forward.csv", index=False); pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
    o = AG + ["Nifty 500 hold"]
    for n in (10, 15):
        q = d[(d.kind == "full") & (d.n == n)]; print("\nfull journey 2007-26, middle of 5 days,", n, "stocks"); print(q.groupby("agent")[["end1", "end2", "end3", "end4", "ret", "maxdd", "low", "worst_frame"]].median().reindex(o).round(3).to_string()); print(q.pivot(index="agent", columns="day", values="final").reindex(o)[DAYS].round(0).to_string()); print("deepest fall", q.groupby("agent").maxdd.min().reindex(o).round(3).to_dict())
        q = d[(d.kind == "random") & (d.n == n)]; r = q.pivot(index="trial", columns="agent", values="ret"); G = q.groupby("agent")
        print("100 random 15-year journeys,", n, "stocks"); print(pd.DataFrame(dict(mean=r.mean(), sd=r.std(), score=(r.mean() - .06) / r.std(), min=r.min(), max=r.max(), final_mid=G.final.median(), final_min=G.final.min(), final_max=G.final.max(), fall_avg=G.maxdd.mean(), fall_worst=G.maxdd.min(), low=G.low.min(), firsts=r[AG].idxmax(axis=1).value_counts(), beat500=r.gt(r["Nifty 500 hold"], axis=0).sum())).reindex(o).round(3).to_string())
    print(round(time.time() - t0), "s")
