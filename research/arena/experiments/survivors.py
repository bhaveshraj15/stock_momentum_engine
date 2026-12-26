"""The two survivors on different days: weekly on each weekday, monthly (weekly market check) on each trading day of the month.
Windows of 3 and 5 years every 6 months, fresh Rs 50,000, after costs and tax. Run from the project root."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import copy, os, pickle, tempfile, time
import numpy as np, pandas as pd
from research.arena import data as D
from research.arena.engine import Blend, Panel, StockBook, pain, run
from research.resmom import markets
F = os.path.join(tempfile.gettempdir(), "survivors.pkl")
END = pd.Timestamp("2026-12-17")
W = [(f"{y}y", s, min(s + pd.DateOffset(years=y) - pd.Timedelta(days=1), END)) for y in (3, 5) for s in pd.date_range("2007-01-01", f"{2027-y}-01-01", freq="6MS")] + [("full", pd.Timestamp("2007-01-01"), None)]
VAR = [("weekly", d) for d in ("Mon", "Tue", "Wed", "Thu", "Fri")] + [("monthly", n) for n in [*range(1, 20), "last", "last week"]]

def base():
    """Panel with every trading day as a possible decision row."""
    raw = pd.read_parquet(markets.NIFTY_PRICES)["Close"]; d = markets.load("n500"); cols = list(d["close"].columns)
    c, o, _ = D.fix_corporate_actions(d["close"], d["open"]); el = d["elig"]; s, _ = D.residual_scores(c, el)
    ok = (el & (c.notna().cumsum() >= 453) & c.notna()).to_numpy(); T = np.arange(len(c))
    sig = dict(weeks=T, elig=ok, vol=np.zeros((len(T), 1), np.float32), ind=np.array([str(d["industry"].get(x, x)) for x in cols]), s_residual=s.to_numpy(np.float32))
    return Panel(pd.concat({"Close": c, "Open": o}, axis=1).astype("float32"), pd.read_parquet(D.ASSETS), sig, pd.DataFrame({"n500": raw["^CRSLDX"]}))

def rows(idx, kind, day):
    """(decision rows, rows where stocks may change)"""
    s = pd.Series(np.arange(len(idx)), idx); wk = [idx.isocalendar().year.values, idx.isocalendar().week.values]; fri = s.groupby(wk).max().sort_values().to_numpy()
    if kind == "weekly":
        q = s[idx.weekday <= ["Mon", "Tue", "Wed", "Thu", "Fri"].index(day)] if day != "Fri" else s
        k = q.index.isocalendar(); r = q.groupby([k.year.values, k.week.values]).max().sort_values().to_numpy(); return r, r
    g = s.groupby(idx.to_period("M"))
    if day == "last week": m = idx[fri].to_period("M"); act = fri[np.r_[m[1:] != m[:-1], False]]
    elif day == "last": act = g.max().to_numpy()
    else: act = g.apply(lambda x: x.iloc[min(day, len(x)) - 1]).to_numpy()
    return np.union1d(fri, act), act

class Monthly:
    def __init__(self, act): self.b = StockBook("residual", 15, sma=100, cap=3, sched="monthturn"); self.b.ex = self.b.buf; self.act = act
    def bind(self, P): self.b.bind(P); self.a = np.isin(P.weeks, self.act); self.first = True
    def decide(self, k, w, navs):
        act = self.a[k] or self.first; self.first = False
        if act: return self.b.decide(k, w, 1.0, navs[-1])
        return {i: None for i in w} if self.b.bull[k] else {}

B = None; C = {}
def init():
    global B; B = pickle.load(open(F, "rb"))
def view(v):
    if v not in C:
        C.clear(); r, act = rows(B.idx, *v); P = copy.copy(B)
        last = pd.Series(np.arange(len(P.idx)), P.idx).groupby(P.idx.to_period("M")).max().to_numpy()
        P.weeks, P.elig, P.sig, P.vol, P.month_turn = r, B.elig[r], {"residual": B.sig["residual"][r]}, B.vol[r], np.isin(r, last); C[v] = P, act
    return C[v]
def job(a):
    v, (k, s, e), cost = a; P, act = view(v)
    r = run(Blend([(1, StockBook("residual", 15, sma=100, cap=3, sched="monthturn"))]) if v[0] == "weekly" else Monthly(act), s, e, P=P, cost_mult=cost); p = pain(r)
    return dict(kind=v[0], day=str(v[1]), win=k, cost=cost, start=str(s.date()), ret=p["cagr"], maxdd=p["maxdd"], trades=p["trades_yr"])
def stats(q):
    r = q.ret; return pd.Series(dict(n=len(r), mean=r.mean(), sd=r.std(), score=(r.mean() - .06) / r.std(), min=r.min(), max=r.max(), worst_fall=q.maxdd.min(), trades=q.trades.mean()))
if __name__ == "__main__":
    t0 = time.time(); P = base(); P.names = list(P.names); pickle.dump(P, open(F, "wb"))
    J = [(v, w, 1.) for v in VAR for w in W] + [(v, W[-1], 2.) for v in VAR]; J.sort(key=lambda j: str(j[0]))
    with Pool(7, initializer=init) as p: d = pd.DataFrame(p.map(job, J, chunksize=17))
    os.remove(F); d.to_csv("output/arena/survivors.csv", index=False); pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    old = pd.read_csv("output/arena/windows.csv").set_index(["name", "kind", "start"]).ret; c1 = d[d.cost == 1]
    for v, n in ((("weekly", "Fri"), "current"), (("monthly", "last week"), "monthly_safe")):
        x = c1[(c1.kind == v[0]) & (c1.day == v[1]) & (c1.win != "full")]; print(n, "largest gap to earlier test:", max(abs(a.ret - old[(n, a.win, a.start)]) for a in x.itertuples()))
    order = [str(v[1]) for v in VAR]
    for k in ("3y", "5y"): print(k); print(c1[c1.win == k].groupby(["kind", "day"]).apply(stats).reindex([(v[0], str(v[1])) for v in VAR]).round(3).to_string())
    f = d[d.win == "full"].pivot_table(index=["kind", "day"], columns="cost", values=["ret", "maxdd", "trades"]).reindex([(v[0], str(v[1])) for v in VAR]); print("full run 2007-26"); print(f.round(3).to_string())
    m = c1[~((c1.kind == "monthly") & (c1.day == "last week"))]
    print("all days pooled"); print(m[m.win != "full"].groupby(["win", "kind"]).apply(stats).round(3).to_string())
    z = m[m.win == "full"].groupby("kind"); print(z.ret.describe().round(3).to_string()); print(z.maxdd.describe().round(3).to_string())
    a = m[m.win != "full"].groupby(["win", "start", "kind"]).ret.mean().unstack(); print("windows where monthly (average day) beats weekly (average day):", (a.monthly > a.weekly).groupby("win").agg(["sum", "count"]).to_string())
    print(round(time.time() - t0), "s")
