"""Both survivors with stocks ranked by Sharpe or Sortino instead of the current score. Same windows, days, costs and tax as survivors.py."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import os, pickle, time
import numpy as np, pandas as pd
import survivors as V
from research.arena import data as D
from research.resmom import markets
from research.resmom.signal_test import scores
SIG = ["sharpe", "sortino", "res_sharpe", "res_sortino"]
VAR = [("weekly", d) for d in ("Mon", "Tue", "Wed", "Thu", "Fri")] + [("monthly", n) for n in (5, 10, 15, "last", "last week")]
SF = V.F + ".in"; S = None
def part(rows):
    c, el, b = pickle.load(open(SF, "rb")); a, z = max(rows[0] - 1100, 0), rows[-1] + 1
    x = scores(c.iloc[a:z], el.iloc[a:z], b.iloc[a:z], .06, [r - a for r in rows])
    return {k: v.to_numpy(np.float32)[[r - a for r in rows]] for k, v in x.items()}
def init(): global S; V.init(); S = pickle.load(open(SF, "rb"))
def job(a):
    s, v, w = a; P, act = V.view(v); P.sig = {"residual": S[s][P.weeks]}; return dict(score=s, **V.job((v, w, 1.)))
if __name__ == "__main__":
    t0 = time.time(); P = V.base(); P.names = list(P.names); pickle.dump(P, open(V.F, "wb"))
    d = markets.load("n500"); c, o, _ = D.fix_corporate_actions(d["close"], d["open"]); el = d["elig"]; b, _ = D.residual_scores(c, el); pickle.dump((c, el, b), open(SF, "wb"))
    T = np.arange(300, len(P.idx))
    with Pool(6) as p: R = p.map(part, np.array_split(T, 24), chunksize=1)
    A = {k: np.vstack([np.full((300, len(c.columns)), np.nan, np.float32)] + [r[k] for r in R]) for k in SIG}; A["residual"] = P.sig["residual"]; pickle.dump(A, open(SF, "wb")); print("scores", round(time.time() - t0), "s", flush=True)
    z = np.load(D.SIG); wk = z["weeks"][z["weeks"] < len(P.idx)][400:]; e = P.elig[wk]                                    # same ranking as the earlier arena scores?
    for k in ("res_sharpe", "res_sortino"):
        n = z["s_" + k][:len(z["weeks"][z["weeks"] < len(P.idx)])][400:]; q = [pd.Series(A[k][w][m]).rank().corr(pd.Series(y[m]).rank()) for w, m, y in zip(wk[::40], e[::40], n[::40])]; print(k, "rank match with earlier scores", round(min(q), 4))
    top = lambda k, w: set(np.argsort(-np.where(P.elig[w] & np.isfinite(A[k][w]), A[k][w], -np.inf))[:15]); print("average number of the top 15 shared with current score", {k: round(np.mean([len(top(k, w) & top("residual", w)) for w in wk]), 1) for k in SIG})
    J = sorted([(s, v, w) for s in SIG for v in VAR for w in V.W], key=lambda j: (str(j[1]), j[0]))
    with Pool(7, initializer=init) as p: r = pd.DataFrame(p.map(job, J, chunksize=20))
    os.remove(SF); os.remove(V.F); r.to_csv("output/arena/survivors_scores.csv", index=False)
    old = pd.read_csv("output/arena/survivors.csv"); old = old[(old.cost == 1) & old.day.isin([str(v[1]) for v in VAR])].assign(score="current"); r = pd.concat([old, r]); pd.set_option("display.width", 200)
    print("live days (Fri / last week)"); print(r[r.day.isin(["Fri", "last week"]) & (r.win != "full")].groupby(["win", "kind", "score"]).apply(V.stats).round(3).to_string())
    q = r[r.day != "last week"]; print("days pooled"); print(q[q.win != "full"].groupby(["win", "kind", "score"]).apply(V.stats).round(3).to_string())
    f = r[r.win == "full"]; print(f.pivot_table(index=["kind", "day"], columns="score", values=["ret", "maxdd"]).round(3).to_string()); print(round(time.time() - t0), "s")
