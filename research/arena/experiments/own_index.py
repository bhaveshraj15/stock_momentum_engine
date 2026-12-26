"""The live rules on Nifty 50, 100 and 500 stocks, each with its own index for the safety rule (Rs 50,000). Run from the project root."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import numpy as np, pandas as pd
from research.arena import data as D
from research.arena.engine import AssetBook, Blend, Panel, StockBook, pain, run
from research.arena.finalists import MEMBERS
from research.resmom import markets
PER = {"2007-26": ("2007-01-01", None), "2013-26": ("2013-01-01", None), "2013-20": ("2013-01-01", "2020-12-31"), "2021-26": ("2021-01-01", None)}
CFG = {"n500": dict(top_n=15, sma=100), "n100": dict(top_n=10, sma=100), "n50": dict(top_n=15, sma=0)}       # frozen settings in research/resmom/config.json

def build(mk):
    raw = pd.read_parquet(markets.NIFTY_PRICES)["Close"]; d = markets.load(mk); cols = list(d["close"].columns)
    c, o, _ = D.fix_corporate_actions(d["close"], d["open"]); el = d["elig"]
    s, _ = D.residual_scores(c.ffill(limit=5), el); ok = (el & (c.notna().cumsum() >= 453) & c.notna()).to_numpy(); we = D.week_ends(c.index)
    ix = pd.DataFrame({"n50": raw["^NSEI"], "n100": raw["^CNX100"], "n500": raw["^CRSLDX"]})
    a = pd.read_parquet(D.ASSETS).copy(); a[("Close", "NIFTY50")] = (ix[mk].dropna() / 100).reindex(a.index); a[("Open", "NIFTY50")] = np.nan
    sig = dict(weeks=we, elig=ok[we], vol=np.zeros((len(we), len(cols)), np.float32), ind=np.array([str(d["industry"].get(x, x)) for x in cols]), s_residual=s.to_numpy(np.float32)[we])
    return Panel(pd.concat({"Close": c, "Open": o}, axis=1).astype("float32"), a, sig, ix), ix[mk], pd.Series(el.sum(axis=1), el.index)
class Book(StockBook):
    def bind(self, P): super().bind(P); self.bull = P.bull(self.sma, self.which)
def bk(which, n, sma, sched): b = Book("residual", n, sma=sma, cap=3, sched=sched); b.which = which; return Blend([(1, b)])
def market(mk):
    P, ix, cnt = build(mk); out = []
    print(mk, "index from", ix.first_valid_index().date(), "gaps", int(ix[ix.first_valid_index():].isna().sum()), "members with prices:", {y: int(v) for y, v in cnt.groupby(cnt.index.year).mean().items() if y in (2007, 2010, 2013, 2018, 2024, 2026)}, flush=True)
    for per, w in PER.items():
        if pd.Timestamp(w[0]) < ix.first_valid_index() + pd.DateOffset(months=5) or (mk == "n50" and per == "2007-26"): continue
        R = [("live rules, own index", bk(mk, 15, 100, "monthturn"))]
        if mk != "n500": R += [("live rules, Nifty 500 index", bk("n500", 15, 100, "monthturn")), ("saved settings", bk(mk, CFG[mk]["top_n"], CFG[mk]["sma"], "monthturn"))]
        else: R += [("live rules, Nifty 100 index", bk("n100", 15, 100, "monthturn")), ("live rules, Nifty 50 index", bk("n50", 15, 100, "monthturn"))]
        R += [("no safety rule", bk(mk, 15, 0, "monthturn")), ("hold index (price only)", Blend([(1, AssetBook("static", every=52, names=("NIFTY50",)))]))] + [("24 similar", bk(mk, n, s, o)) for n, s, o in MEMBERS]
        for name, s in R:
            r = run(s, *w, P=P); p = pain(r); n = r["nav"]; x = n.pct_change().dropna() - .06/252
            out.append(dict(per=per, market=mk, name=name, cagr=p["cagr"], maxdd=p["maxdd"], sharpe=x.mean()/x.std()*252**.5, sortino=x.mean()/np.sqrt((np.minimum(x, 0)**2).mean())*252**.5, trades_yr=p["trades_yr"], invested=p["invested"], end=r["end_value"]))
    return out
if __name__ == "__main__":
    with Pool(3) as p: d = pd.DataFrame(sum(p.map(market, ["n500", "n100", "n50"], chunksize=1), []))
    d.to_csv("output/arena/own_index.csv", index=False); pd.set_option("display.width", 200)
    print(d.groupby(["per", "name", "market"]).median(numeric_only=True).round(3).to_string())
