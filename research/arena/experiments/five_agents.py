"""Five agents, one Rs 50,000 each, in randomly chosen 5-year periods. Same period, weekday and hidden stocks for all agents in a trial.
After costs and tax. Seed fixed before the first run. Run from the project root."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import copy, os, pickle, time
import numpy as np, pandas as pd
import survivors as V, survivors_scores as Q
from research.arena import data as D
from research.arena.engine import Blend, StockBook, pain, run
from research.resmom import markets
SF, S = Q.SF, None; AG = ["Return", "Sharpe + step 5", "Sortino + step 5", "Sharpe, no step 5", "Sortino, no step 5"]; DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
def init(): global S; V.init(); S = pickle.load(open(SF, "rb"))
def job(a):
    trial, set_, s, e, day, hide, ag, n = a; P0, _ = V.view(("weekly", day)); P = copy.copy(P0); P.sig = {"x": S[ag][P.weeks]}
    if hide is not None: P.elig = P.elig & (np.random.default_rng(hide).random(P.ns) >= .2)
    r = run(Blend([(1, StockBook("x", n, sma=100, cap=3, sched="monthturn"))]), s, e, P=P); p = pain(r)
    return dict(trial=trial, set=set_, start=str(s.date()), end=str(e.date()), day=day, agent=ag, n=n, final=r["end_value"], ret=p["cagr"], maxdd=p["maxdd"], low=float(r["nav"].min()))
def hold(ix, s, e):
    x = ix[s:e]; q = 5e4 * .999 / x.iloc[0]; v = q * x.iloc[-1] * .999; v -= max(v - 5e4 - 125000, 0) * .125; y = (x.index[-1] - x.index[0]).days / 365.25
    return dict(final=v, ret=(v / 5e4) ** (1 / y) - 1, maxdd=(x / x.cummax() - 1).min(), low=float((q * x).min()))
if __name__ == "__main__":
    t0 = time.time(); P = V.base(); P.names = list(P.names); pickle.dump(P, open(V.F, "wb"))
    d = markets.load("n500"); c, o, _ = D.fix_corporate_actions(d["close"], d["open"]); el = d["elig"]; b, _ = D.residual_scores(c, el); pickle.dump((c, el, b), open(SF, "wb")); L = len(P.idx)
    with Pool(6) as p: R = p.map(Q.part, np.array_split(np.arange(300, L), 24), chunksize=1)
    A = {k: np.vstack([np.full((300, len(c.columns)), np.nan, np.float32)] + [r[k] for r in R]) for k in ("sharpe", "sortino")}; ret = P.sig["residual"][:L]
    lr = np.log(c).diff(); lr = lr.where(np.isfinite(lr)).clip(-.4, .4); m = lr.where(el).mean(axis=1); vm = m.rolling(756, min_periods=453).var()
    beta = lr.rolling(756, min_periods=453).cov(m).div(vm, axis=0); own = np.sqrt((lr.rolling(756, min_periods=453).var() - beta.pow(2).mul(vm, axis=0)).clip(lower=1e-10))
    x = m - .06/252; r = x.rolling(231, min_periods=208); mk = {"sharpe": (r.mean() / r.std()).shift(21) * 252**.5, "sortino": (r.mean() / np.sqrt((x.clip(upper=0)**2).rolling(231, min_periods=208).mean())).shift(21) * 252**.5}
    Z = {"Return": ret}
    for k, nm in (("sharpe", "Sharpe"), ("sortino", "Sortino")):
        raw = A[k] - beta.mul(mk[k], axis=0).to_numpy()[:L]; ok = np.isfinite(ret); Z[nm + ", no step 5"] = np.where(ok, raw, np.nan).astype(np.float32); Z[nm + " + step 5"] = np.where(ok, raw / own.to_numpy()[:L], np.nan).astype(np.float32)
    pickle.dump(Z, open(SF, "wb")); print("scores", round(time.time() - t0), "s", flush=True)
    g = np.random.default_rng(20261226); lo, hi = P.idx.searchsorted(pd.Timestamp("2007-01-01")), P.idx.searchsorted(P.idx[-1] - pd.DateOffset(years=5), side="right") - 1
    T = [(i, "random", P.idx[a], min(P.idx[a] + pd.DateOffset(years=5) - pd.Timedelta(days=1), P.idx[-1]), DAYS[w], None) for i, (a, w) in enumerate(zip(g.integers(lo, hi + 1, 200), g.integers(0, 5, 200)))]
    T += [(t[0], "hidden", *t[2:5], 1000 + t[0]) for t in T]
    J = sorted([(*t, ag, n) for t in T for ag in AG for n in (10, 15)], key=lambda j: j[4])
    with Pool(7, initializer=init) as p: R = p.map(job, J, chunksize=25)
    os.remove(SF); os.remove(V.F); ix = P.index["n500"]
    d = pd.DataFrame(R + [dict(trial=t[0], set=t[1], start=str(t[2].date()), end=str(t[3].date()), day=t[4], agent="Nifty 500 hold", n=n, **hold(ix, t[2], t[3])) for t in T for n in (10, 15)]); d.to_csv("output/arena/five_agents.csv", index=False)
    pd.set_option("display.width", 220)
    def table(q):
        r = q.pivot(index="trial", columns="agent", values="ret"); w = r[AG].idxmax(axis=1).value_counts(); g = q.groupby("agent")
        return pd.DataFrame(dict(mean=r.mean(), sd=r.std(), score=(r.mean() - .06) / r.std(), min=r.min(), max=r.max(), final_mid=g.final.median(), final_min=g.final.min(), final_max=g.final.max(), fall_avg=g.maxdd.mean(), fall_worst=g.maxdd.min(), low=g.low.min(), lost=(r < 0).sum(), beat500=r.gt(r["Nifty 500 hold"], axis=0).sum(), firsts=w, beats_return=r.gt(r["Return"], axis=0).sum())).reindex(AG + ["Nifty 500 hold"])
    for n in (10, 15):
        for lab, q in (("20 random periods", d[(d.set == "random") & (d.trial < 20)]), ("200 random periods", d[d.set == "random"]), ("200 periods, 20% of stocks hidden", d[d.set == "hidden"])): print("\n", n, "stocks |", lab); print(table(q[q.n == n]).round(3).to_string())
    q = d[(d.set == "random") & (d.n == 10)]; print(q[q.trial < 20].pivot(index=["trial", "start", "end", "day"], columns="agent", values="ret").sort_index().round(3)[AG + ["Nifty 500 hold"]].to_string())
    r = q.pivot(index="trial", columns="agent", values="ret").sort_index(); B = [r.iloc[i:i+20] for i in range(0, 200, 20)]; print("each block of 20: score order"); print(pd.DataFrame([((x.mean() - .06) / x.std()) for x in B]).round(2)[AG].to_string()); print(pd.DataFrame([x.mean() for x in B]).round(3)[AG].to_string())
    print(round(time.time() - t0), "s")
