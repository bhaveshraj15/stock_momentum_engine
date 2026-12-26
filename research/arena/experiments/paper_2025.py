"""Replay of the new live strategy as a paper account from January 2025, Rs 50,000. Run from the project root.
Main account: the live engine and config. Tax and other check days: the arena engine."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import copy
import numpy as np, pandas as pd
import survivors as V
from research.arena.data import fix_corporate_actions
from research.arena.engine import Blend, StockBook, steps
from research.resmom import markets as M
from research.resmom.engine import Config, backtest, sortino_scores
from research.resmom.live import config_for
import os; os.makedirs("output/arena/paper_2025", exist_ok=True)
OUT, A = "output/arena/paper_2025/", "2025-01-01"
d = M.load("n500"); c, o, _ = fix_corporate_actions(d["close"], d["open"]); el, ix, ind = d["elig"], d["index"], d["industry"]
new, old = config_for("n500"), Config(**{**M.costs("n500"), **dict(top_n=15, buffer=30, exit_rank=60, sma=100, max_per_industry=3)})
S = {"new": sortino_scores(c, el), "old": __import__("research.resmom.engine", fromlist=["x"]).residual_scores(c, el)[0]}
go = lambda cfg, s, c=c, o=o: backtest(c, o, el, cfg, start=A, score=s, mkt_index=ix, industry=ind, first_trade_now=True)
R = {"new": go(new, S["new"]), "old": go(old, S["old"])}; raw = go(new, d["score_sortino"], d["close"], d["open"])
f = lambda n: (round(n.iloc[-1]), round(n.iloc[-1] / 5e4 - 1, 3), round((n / n.cummax() - 1).min(), 3), (n / n.cummax() - 1).idxmin().date(), round(n.min()))
i = ix.reindex(c.index).ffill().loc[A:]; i = i / i.iloc[0] * 5e4 * .999; R["index"] = None
print("days", R["new"].nav.index[0].date(), R["new"].nav.index[-1].date()); print("before tax: final, total, worst fall, on, lowest")
for k, n in (("new", R["new"].nav), ("old", R["old"].nav), ("Nifty 500", i), ("new, prices without split repair", raw.nav)): print(k, f(n))
N = pd.DataFrame({"new": R["new"].nav, "old": R["old"].nav, "nifty": i}); y = N.resample("YE").last(); print("by year\n", (y / y.shift().fillna(5e4) - 1).round(3).to_string())
q = N.resample("QE").last(); print("by quarter\n", (q / q.shift().fillna(5e4) - 1).round(3).to_string())
t = R["new"].trades; t.to_csv(OUT + "trades.csv", index=False); N.to_csv(OUT + "daily_value.csv"); print("orders", len(t), "old", len(R["old"].trades), "cost", round((t.qty.abs() * t.price * .0017 + 10).sum()))
lots, done = {}, []                                    # completed trades, FIFO
for r in t.itertuples():
    l = lots.setdefault(r.asset, []); q_ = r.qty
    if q_ > 0: l.append([r.date, q_, r.price]); continue
    q_ = -q_
    while q_ > 1e-9: x = min(q_, l[0][1]); done.append((r.asset, l[0][0], r.date, x, l[0][2], r.price)); l[0][1] -= x; q_ -= x; l[0][1] < 1e-9 and l.pop(0)
D = pd.DataFrame(done, columns=["stock", "bought", "sold", "qty", "buy", "sell"]); D["pct"] = D.sell / D.buy - 1; D["gain"] = D.qty * (D.sell - D.buy); D["days"] = (D.sold - D.bought).dt.days; D.to_csv(OUT + "closed.csv", index=False)
print("closed trades\n", D.round(3).to_string()); print("won", (D.gain > 0).sum(), "of", len(D))
h = R["new"].holdings; last = c.ffill().iloc[-1]; print("held now"); [print(s, n_, "bought", lots[s][0][0].date(), round(lots[s][0][2], 1), "now", round(last[s], 1), round(last[s] / lots[s][0][2] - 1, 3)) for s, n_ in h.items()]; print("cash", round(R["new"].cash), "pending", R["new"].pending)
print("share of days fully in cash", round((R["new"].invested < .01).mean(), 2)); b = i.index[R["new"].invested.reindex(i.index).fillna(0) < .01]; g = np.split(b, np.flatnonzero(np.diff(c.index.get_indexer(b)) > 1) + 1); print("cash periods", [(str(x[0].date()), str(x[-1].date())) for x in g if len(x)])
# after tax and on every check day (this panel ends 2026-12-17)
P0 = V.base(); P0.names = list(P0.names); V.B = P0; n0 = len(P0.idx); T = {}
for k, s, n, sh in (("new", S["new"], 5, 1), ("new + 25% cash", S["new"], 5, .75), ("old", S["old"], 15, 1)):
    Z = s.reindex(index=P0.idx, columns=P0.stock_names).to_numpy(np.float32)
    for day in ("Mon", "Tue", "Wed", "Thu", "Fri"):
        P, _ = V.view(("weekly", day)); P = copy.copy(P); P.sig = {"x": Z[P.weeks]}
        for tax in (False, True):
            w = steps(Blend([(sh, StockBook("x", n, sma=100, cap=3, sched="monthturn"))]), A, None, tax, P)
            while True:
                try: next(w)
                except StopIteration as e: r = e.value; break
            v = r["nav"]; T[k, "after tax" if tax else "before tax", day] = (round(r["end_value"]), round((v / v.cummax() - 1).min(), 3))
print("arena engine to", P0.idx[-1].date()); print(pd.Series(T).unstack().to_string()); print("live engine on the same last day", round(R["new"].nav[P0.idx[-1]]), round(i[P0.idx[-1]]))
