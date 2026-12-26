"""The score of today's top stocks worked out step by step, separately from the engine, plus affordability at today's prices."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np, pandas as pd
from research.resmom import markets
d = markets.load("n500"); c, el, S = d["close"], d["elig"], d["score_residual"]; t = c.index[-1]
lr = np.log(c).diff().clip(-.4, .4); m = lr.where(el).mean(axis=1); s = S.loc[t].where(el.loc[t]).dropna().sort_values(ascending=False); print(t.date(), len(s))
for i in s.index[:4]:
    x = pd.concat([lr[i], m], axis=1).iloc[-756:].dropna(); x.columns = ["s", "m"]; beta = x.s.cov(x.m) / x.m.var(); vol = np.sqrt(x.s.var() - beta**2 * x.m.var())
    a, b = lr[i].iloc[-252:-21].sum(), m.iloc[-252:-21].sum(); r = a - beta * b
    print(i, "stock rise", round(np.exp(a) - 1, 4), "log", round(a, 4), "| market", round(b, 4), "beta", round(beta, 3), "| left over", round(r, 4), "| daily wobble", round(vol, 5), "x sqrt231 =", round(vol * 231**.5, 4), "| score", round(r / (vol * 231**.5), 3), "engine", round(s[i], 3), "days", len(x))
px = c.loc[t, s.index]
for cap in (50000, 75000):
    for n in (5, 8, 10, 15): lim = (cap / n - 10) / 1.0127; print(cap, n, "slot", round(cap / n), "| too expensive: of top", n, int((px.iloc[:n] > lim).sum()), "| of top 30:", int((px.iloc[:30] > lim).sum()), "| of all:", round((px > lim).mean(), 3), "| left idle by whole shares, top 30 affordable:", round((1 - np.floor(lim / px.iloc[:30][px.iloc[:30] <= lim]) * px.iloc[:30][px.iloc[:30] <= lim] / (cap / n)).mean(), 3), "| cost each way", round(.0017 + 10 / (cap / n), 4))
