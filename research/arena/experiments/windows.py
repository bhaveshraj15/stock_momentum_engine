"""Every strategy with a fresh Rs 50,000 in each window: 1-, 3- and 5-year windows, one every 6 months.
Nifty 500 index throughout. After costs and tax, as if everything is sold on the last day. Run from the project root."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import itertools, os, pickle, tempfile, time
import numpy as np, pandas as pd
import car_calm, car_filter as CF, index_500 as I, ema_ladder as L, own_index, sharegenius as SG, stop_loss as SL
from research.arena.engine import AssetBook, Blend, StockBook, pain, run
from research.arena.finalists import BASE, build
from research.arena.tournament import CORE
END = pd.Timestamp("2026-12-17"); MEM = list(itertools.product((8, 10, 15), (100, 200), (0, 2)))
SGF = os.path.join(tempfile.gettempdir(), "sg_windows.pkl")
def windows():
    W = [("1y", s, s + pd.DateOffset(years=1) - pd.Timedelta(days=1)) for s in pd.date_range("2007-01-01", "2026-01-01", freq="6MS")]
    for y in (3, 5): W += [(f"{y}y", s, s + pd.DateOffset(years=y) - pd.Timedelta(days=1)) for s in pd.date_range("2007-01-01", f"{2027-y}-01-01", freq="6MS")]
    return [(k, s, min(e, END)) for k, s, e in W]
class Sched:
    """weekly_strict: rank limit 30 every week. monthly: act only at each month's last week. monthly_safe: same, but the 100-day rule is checked weekly."""
    def __init__(self, mode, n=15, sma=100): self.mode, self.b = mode, StockBook("residual", n, sma=sma, cap=3, sched="monthturn"); self.b.ex = self.b.buf
    def bind(self, P):
        self.b.bind(P); m = P.idx[P.weeks].to_period("M"); self.last = np.r_[m[1:] != m[:-1], False]; self.first = True
    def decide(self, k, w, navs):
        act = self.mode == "weekly_strict" or self.last[k] or self.first; self.first = False
        if act: return self.b.decide(k, w, 1.0, navs[-1])
        if self.mode == "monthly_safe" and not self.b.bull[k]: return {}
        return {i: None for i in w}
S15 = lambda **k: StockBook("residual", 15, **{**dict(sma=100, cap=3, sched="monthturn"), **k})
def car(lim, n=15, sma=100, sched="monthturn"): b = CF.CarBook("residual", n, sma=sma, cap=3, sched=sched); b.need, b.limit = 10, lim; return Blend([(1, b)])
ONE = {"current": lambda: Blend([(1, S15())]), "weekly_strict": lambda: Sched("weekly_strict"), "monthly": lambda: Sched("monthly"), "monthly_safe": lambda: Sched("monthly_safe"),
       "current_25_cash": lambda: Blend([(.75, S15())]), "current_40_cash": lambda: Blend([(.6, S15())]), "no_safety_rule": lambda: Blend([(1, S15(sma=0))]),
       "ladder_on_top": lambda: I.Lad(S15(), L.LAD["yours"]), "ladder_instead": lambda: I.Lad(S15(sma=0), L.LAD["yours"]),
       "car_strict": lambda: car(None), "car_top30": lambda: car(30), "thirds": lambda: Blend([(1, AssetBook("static", every=52, names=CORE))]),
       "hold_nifty500": lambda: Blend([(1, AssetBook("static", every=52, names=("NIFTY50",)))])}
MANY = {"similar_24": lambda m: Blend([(1, StockBook("residual", m[0], sma=m[1], sched=m[2]))]), "calm_mix": lambda m: build(BASE, *m),
        "calm_35_stocks": lambda m: car_calm.mix("none", m, .35), "calm_car_top30": lambda m: car_calm.mix("car10_top30", m)}
_O = {}
def own(mk):
    if mk not in _O: _O[mk] = own_index.build(mk)[0]
    return _O[mk]
def job(a):
    name, m, (kind, s, e) = a; P = I.pan("500price")
    if name.startswith("sg_"):
        if SG.D is None: SG.init(SGF)
        r = SG.sim(SG.D, name[3:], start=s, end=e, seed=m)
    elif name.startswith("stop_"):
        SL.ns.update(STOP=int(name[5:]) / 100, MODE="order", WAITW=0, LOW=SL.lows(P)[0]); b = SL.Book("residual", 15, sma=100, cap=3, sched="monthturn"); b.which = "n500"; r = SL.srun(Blend([(1, b)]), s, e, P)
    elif name.startswith("own_"): r = run(own_index.bk(name[4:], 15, 100, "monthturn"), s, e, P=own(name[4:]))
    else: r = run(ONE[name]() if m is None else MANY[name](m), s, e, P=P)
    n = r["nav"]; p = pain(r); x = n.pct_change().dropna() - .06/252; sd = x.std(); dn = np.sqrt((np.minimum(x, 0)**2).mean())
    ret = r["end_value"] / 5e4 - 1 if kind == "1y" else p["cagr"]
    return dict(name=name, kind=kind, start=s.date(), end=e.date(), ret=ret, maxdd=p["maxdd"], sharpe=x.mean()/sd*252**.5 if sd > 1e-6 else np.nan, sortino=x.mean()/dn*252**.5 if dn > 1e-6 else np.nan, trades=p["trades_yr"], invested=p["invested"])
if __name__ == "__main__":
    t0 = time.time(); P = I.pan("500price"); np.save(CF.F, CF.streak(P.C[:, :P.ns])[P.weeks]); pickle.dump(SG.load(), open(SGF, "wb"))
    a = run(ONE["current"](), "2007-01-01", None, P=P); print("current, 2007-26:", round(pain(a)["cagr"], 3), round(pain(a)["maxdd"], 3))
    W = windows(); J = [(n, None, w) for n in [*ONE, "stop_2", "stop_3", "stop_5"] for w in W] + [(n, m, w) for n in MANY for m in MEM for w in W]
    J += [("sg_" + r, s, w) for r in ("dukan", "car", "swing", "boh1", "boh2", "breakout", "posi") for s in ((0,) if r == "dukan" else (0, 1, 2)) for w in W]
    J2 = [("own_n100", None, w) for w in W] + [("own_n50", None, w) for w in W if w[1].year >= 2013]
    with Pool(7) as p: R = p.map(job, J, chunksize=12)
    with Pool(2) as p: R += p.map(job, J2, chunksize=len(J2) // 2 + 1)
    os.remove(CF.F); os.remove(SGF)
    d = pd.DataFrame(R).groupby(["name", "kind", "start", "end"]).median().reset_index(); d.to_csv("output/arena/windows.csv", index=False)
    print(round(time.time() - t0), "s")
