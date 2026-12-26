"""Risk counted once: return is divided by the stock's own jumpiness in step 5, Sharpe and Sortino are not. Weekly strategy, Rs 50,000, all weekdays, windows as in survivors.py."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import os, pickle, time
import numpy as np, pandas as pd
import survivors as V, survivors_scores as Q
from research.arena import data as D
from research.arena.engine import Blend, StockBook, pain, run
from research.resmom import markets
SF = Q.SF; S = None
def init(): global S; V.init(); S = pickle.load(open(SF, "rb"))
def job(a):
    s, d, n, (k, st, e) = a; P, _ = V.view(("weekly", d)); P.sig = {"x": S[s][P.weeks]}
    r = run(Blend([(1, StockBook("x", n, sma=100, cap=3, sched="monthturn"))]), st, e, P=P); p = pain(r)
    return dict(score=s, day=d, n=n, win=k, start=str(st.date()), ret=p["cagr"], maxdd=p["maxdd"], trades=p["trades_yr"])
if __name__ == "__main__":
    t0 = time.time(); P = V.base(); P.names = list(P.names); pickle.dump(P, open(V.F, "wb"))
    d = markets.load("n500"); c, o, _ = D.fix_corporate_actions(d["close"], d["open"]); el = d["elig"]; b, _ = D.residual_scores(c, el); pickle.dump((c, el, b), open(SF, "wb"))
    T = np.arange(300, len(P.idx))
    with Pool(6) as p: R = p.map(Q.part, np.array_split(T, 24), chunksize=1)
    A = {k: np.vstack([np.full((300, len(c.columns)), np.nan, np.float32)] + [r[k] for r in R]) for k in Q.SIG}; ret = P.sig["residual"]
    lr = np.log(c).diff(); lr = lr.where(np.isfinite(lr)).clip(-.4, .4); m = lr.where(el).mean(axis=1); vm = m.rolling(756, min_periods=453).var()
    beta = lr.rolling(756, min_periods=453).cov(m).div(vm, axis=0); own = np.sqrt((lr.rolling(756, min_periods=453).var() - beta.pow(2).mul(vm, axis=0)).clip(lower=1e-10))
    x = m - .06/252; r = x.rolling(231, min_periods=208); msh = (r.mean() / r.std()).shift(21) * 252**.5; mso = (r.mean() / np.sqrt((x.clip(upper=0)**2).rolling(231, min_periods=208).mean())).shift(21) * 252**.5
    beta, own, msh, mso = (z.iloc[:len(P.idx)] for z in (beta, own, msh, mso)); ret, P.elig = ret[:len(P.idx)], P.elig[:len(P.idx)]
    ok = np.isfinite(ret); lit = lambda a, k: np.where(ok, (a - beta.mul(k, axis=0)).to_numpy(np.float32), np.nan)
    fr = lambda a: pd.DataFrame(np.where(P.elig & ok, a, np.nan)).rank(axis=1, pct=True).to_numpy(np.float32)
    Z = {"return (current)": ret, "sharpe, no step 5": lit(A["sharpe"], msh), "sortino, no step 5": lit(A["sortino"], mso), "market out, then sharpe": A["res_sharpe"], "market out, then sortino": A["res_sortino"]}
    Z["three averaged"] = (fr(ret) + fr(Z["sharpe, no step 5"]) + fr(Z["sortino, no step 5"])) / 3
    w = len(P.idx) - 1; i = int(np.nanargmax(np.where(P.elig[w], ret[w], np.nan))); print("hand check", P.stock_names[i], "sharpe", round(float(A["sharpe"][w, i]), 3), "beta", round(float(beta.iloc[w, i]), 3), "market sharpe", round(float(msh.iloc[w]), 3), "score", round(float(Z["sharpe, no step 5"][w, i]), 3))
    pickle.dump(Z, open(SF, "wb")); print("scores", round(time.time() - t0), "s", flush=True)
    top = lambda a, w: set(np.argsort(-np.where(P.elig[w] & np.isfinite(a[w]), a[w], -np.inf))[:10]); W = range(1200, len(P.idx), 5)
    print("of the top 10, shared with current:", {k: round(float(np.mean([len(top(v, w) & top(ret, w)) for w in W])), 1) for k, v in Z.items()})
    J = sorted([(s, dy, n, w) for s in Z for dy in ("Mon", "Tue", "Wed", "Thu", "Fri") for n in (10, 15) for w in V.W], key=lambda j: j[1])
    with Pool(7, initializer=init) as p: r = pd.DataFrame(p.map(job, J, chunksize=30))
    os.remove(SF); os.remove(V.F); r.to_csv("output/arena/step_one_even.csv", index=False); pd.set_option("display.width", 200)
    for w in ("3y", "5y"): print(w); print(r[r.win == w].groupby(["n", "score"]).apply(V.stats).round(3).to_string())
    f = r[r.win == "full"]; g = f.groupby(["n", "score"]); print(pd.concat([g.ret.mean(), g.maxdd.mean(), g.maxdd.min().rename("worst_day")], axis=1).round(3).to_string())
    q = r[r.win != "full"].pivot_table(index=["n", "win", "day", "start"], columns="score", values="ret"); print("share of windows above current:"); print(q.gt(q["return (current)"], axis=0).groupby(["n", "win"]).mean().round(2).T.to_string())
    o = pd.read_csv("output/arena/how_many.csv"); o = o[(o.kind == "weekly") & (o.cap == 50000)].set_index(["n", "day", "win", "start"]).ret; y = r[r.score == "return (current)"].set_index(["n", "day", "win", "start"]).ret; print("current matches earlier run:", float((y - o.reindex(y.index)).abs().max())); print(round(time.time() - t0), "s")
