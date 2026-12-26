"""The five steps for one date with return, Sharpe or Sortino in step 1 (step 5 kept in all three)."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np, pandas as pd
from research.resmom import markets
from research.resmom.signal_test import scores
d = markets.load("n500"); c, el, S = d["close"], d["elig"], d["score_residual"]; t = len(c) - 1
lr = np.log(c).diff(); lr = lr.where(np.isfinite(lr)).clip(-.4, .4); m = lr.where(el).mean(axis=1); s = S.iloc[t].where(el.iloc[t]).dropna()
def ratios(x):
    e = x - .06 / 252; return pd.Series(dict(ret=x.sum(), sharpe=e.mean() / e.std() * 252**.5, sortino=e.mean() / np.sqrt((e.clip(upper=0)**2).mean()) * 252**.5))
F = lr.iloc[t - 251:t - 20]; mk = ratios(m.iloc[t - 251:t - 20]); print(c.index[t].date(), "window days", len(F), F.index[0].date(), F.index[-1].date()); print("market", mk.round(4).to_dict())
rows = {}
for i in s.index:
    x = pd.concat([lr[i], m], axis=1).iloc[-756:].dropna(); x.columns = ["s", "m"]; b = x.s.cov(x.m) / x.m.var(); v = np.sqrt(x.s.var() - b**2 * x.m.var()) * 231**.5
    r = ratios(F[i].dropna()); rows[i] = {**{f"1_{k}": r[k] for k in r.index}, "beta": b, "own_vol": v, **{f"4_{k}": r[k] - b * mk[k] for k in r.index}, **{f"score_{k}": (r[k] - b * mk[k]) / v for k in r.index}}
T = pd.DataFrame(rows).T; pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
q = scores(c, el, S, .06, [t]); print("matches engine: return", float((T.score_ret - s).abs().max()), {k: float((T[f"1_{k}"] - q[k].iloc[t].reindex(T.index)).abs().max()) for k in ("sharpe", "sortino")})
R = T[[f"score_{k}" for k in ("ret", "sharpe", "sortino")]].rank(ascending=False); print(T.loc["SANSERA.NS"].round(4).to_string()); print("ranks", R.loc["SANSERA.NS"].to_dict())
for k in ("ret", "sharpe", "sortino"): print(k, [f"{i[:-3]} {v:.1f}" for i, v in T[f"score_{k}"].nlargest(10).items()])
