"""
research/rotation_checks.py
---------------------------
Robustness checks for the ETF rotation candidate found by research/etf_rotation.py.

  1. Family plateau: all neighbours of the candidate structure
  2. Split-half: choose using 2006-2015 windows only, look at 2016-now
  3. Leave-one-sleeve-out (is it all gold / Nasdaq?)
  4. Costs x2, no interest on cash, biweekly instead of weekly
  5. Calendar years vs Sensex / gold / Nifty 100 stock rule, and a 50/50 blend

    python -m research.rotation_checks
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from research.etf_rotation import CASH, OUT, engine, load_set, nav_stats, score, windows
from research.sim import PortConfig, simulate

CAND = dict(lb=(6, 12), skip=0, mode="sharpe", absf="12m", top_n=3, sell_rank=6)


def run(P, lb=CAND["lb"], skip=CAND["skip"], mode=CAND["mode"], absf=CAND["absf"],
        top_n=CAND["top_n"], sell_rank=CAND["sell_rank"], fees=0.001, fix=10.0, cash=CASH,
        rebalance="weekly", start="2006-01-01"):
    se = engine(P, lb, skip, mode, absf)
    if rebalance != "weekly":
        from research.signals import SignalEngine
        se.cfg = replace(se.cfg, rebalance=rebalance)
    tl = se.timeline(start_row=0, max_len=40)
    s = int(P.index.searchsorted(pd.Timestamp(start))); e = len(P.index) - 1
    pc = PortConfig(top_n=top_n, buffer=sell_rank - top_n, weighting="drift", fees=fees, fill="next_open",
                    on_empty="cash", capital=50_000, whole_shares=True, fee_fixed=fix, cash_rate=cash)
    r = simulate(P, tl, s, e, pc, rfr=0.065, return_nav=True)
    return pd.Series(r["nav"], index=P.index[s:e + 1]), r


def load_without(drop):
    from research.signals import Panels
    raw = pd.read_parquet("data/master/etf_sleeves.parquet")
    raw = raw.loc[:, ~raw.columns.get_level_values(1).isin(drop)]
    return Panels(raw, benchmark="^BSESN", rfr=0.065)


def line(label, nav, r=None):
    c, d = nav_stats(nav)
    x = f"  {label:42s} CAGR {c:6.1%}  maxDD {d:6.1%}"
    if r is not None:
        x += f"  trades/yr {r['trades_per_year']:4.0f}  in cash {r['pct_cash_days']:4.0%}"
    return x


def main():
    out = [__doc__]
    g = pd.read_parquet(f"{OUT}/etf_grid.parquet")
    years = sorted(int(c[1:5]) for c in g.columns if c.startswith("w") and c.endswith("_c"))
    g["rscore"] = score(g, years)

    # 1. family
    out.append("\n1. FAMILY: score=sharpe, 12m absolute filter, all lookbacks/skips, top_n x sell_rank")
    fam = g[(g["score"] == "sharpe") & (g["absf"] == "12m")]
    piv = fam.groupby(["top_n", "sell_rank"]).agg(cagr_med=("cagr", "median"), dd_med=("maxdd", "median"),
                                                   cagr_min=("cagr", "min"), dd_worst=("maxdd", "min"))
    out.append(piv.map("{:.1%}".format).to_string())
    out.append("\n   same, returns score instead of sharpe:")
    fam2 = g[(g["score"] == "returns") & (g["absf"] == "12m")]
    out.append(fam2.groupby(["top_n", "sell_rank"]).agg(cagr_med=("cagr", "median"), dd_med=("maxdd", "median"))
               .map("{:.1%}".format).to_string())
    out.append("\n   no absolute filter, sharpe:")
    fam3 = g[(g["score"] == "sharpe") & (g["absf"] == "none")]
    out.append(fam3.groupby(["top_n", "sell_rank"]).agg(cagr_med=("cagr", "median"), dd_med=("maxdd", "median"))
               .map("{:.1%}".format).to_string())

    # 2. split-half selection
    first = [y for y in years if y + 3 <= 2016]
    g["score_first"] = score(g, first)
    navs = pd.read_parquet(f"{OUT}/etf_navs.parquet")
    out.append(f"\n2. SPLIT-HALF: choose on windows {first[0]}-{first[-1] + 3} only, then 2016-now")
    def later(key):
        s = navs[key]; s = s[s.index >= "2015-12-01"]
        return nav_stats(s)
    for lab, sel in [("best 1 by first-half score", g.nlargest(1, "score_first")),
                     ("best 10 (median)", g.nlargest(10, "score_first")),
                     ("best 50 (median)", g.nlargest(50, "score_first")),
                     ("all 864 (median)", g)]:
        st = [later(f"{r.lookback}|{r.skip}|{r.score}|{r.absf}|{r.top_n}|{r.sell_rank}") for r in sel.itertuples()]
        c = np.median([a for a, _ in st]); d = np.median([b for _, b in st])
        out.append(f"  {lab:32s} 2016-now CAGR {c:6.1%}  maxDD {d:6.1%}")
    ck = f"6+12|0|sharpe|12m|3|6"
    c, d = later(ck); out.append(f"  {'candidate (chosen on full data)':32s} 2016-now CAGR {c:6.1%}  maxDD {d:6.1%}")
    later_score = pd.Series(score(g, [y for y in years if y >= 2016]))
    rc = g["score_first"].rank().reset_index(drop=True).corr(later_score.rank())
    out.append(f"  rank correlation first-half score vs 2016+ score: {rc:.2f}")

    # 3-4. sensitivity on the candidate
    P = load_set("etf")
    base, rb = run(P)
    out.append(f"\n3. CANDIDATE {CAND}")
    out.append(line("base (weekly, 0.1%+Rs10, cash 6%)", base, rb))
    for lab, kw in [("costs x2 (0.2% + Rs 20)", dict(fees=0.002, fix=20.0)),
                    ("cash earns 0%", dict(cash=0.0)),
                    ("biweekly checks", dict(rebalance="biweekly")),
                    ("monthly checks", dict(rebalance="monthly")),
                    ("start 2008 (after more sleeves exist)", dict(start="2008-01-01")),
                    ("start 2011 (all sleeves exist)", dict(start="2011-01-01")),
                    ("start 2016", dict(start="2016-01-01"))]:
        n, r = run(P, **kw)
        out.append(line(lab, n, r))
    out.append("\n   leave one sleeve out:")
    for t in list(P.tickers):
        n, r = run(load_without([t]))
        out.append(line(f"without {t}", n, r))
    n, r = run(load_without(["GOLD", "SILVER", "NASDAQ100", "SP500", "HANGSENG"]))
    out.append(line("ONLY Indian sleeves (no gold/silver/foreign)", n, r))
    n, r = run(load_without(["SILVER"]))
    n2, r2 = run(load_without(["GOLD", "SILVER"]))
    out.append(line("without gold AND silver", n2, r2))

    # 5. calendar years + blend
    gn = pd.read_parquet(f"{OUT}/n100_navs.parquet")
    stock = gn["12|0|returns|none|10|30"].dropna()
    etf_m = base.resample("ME").last()
    sx = P.bench.loc[base.index[0]:].resample("ME").last()
    gold = P.close_df["GOLD"].loc[base.index[0]:].resample("ME").last()
    df = pd.DataFrame({"ETF rotation": etf_m, "N100 stocks (12m, hold 10, sell>30)": stock,
                       "Sensex (price)": sx, "Gold": gold}).dropna()
    mr = df.pct_change().dropna()
    blend = (1 + 0.5 * mr.iloc[:, 0] + 0.5 * mr.iloc[:, 1]).cumprod()   # monthly rebalanced 50/50
    df["50/50 ETF + N100"] = blend.reindex(df.index).fillna(1.0) * 1.0
    df["50/50 ETF + N100"] = df["50/50 ETF + N100"] / df["50/50 ETF + N100"].iloc[0]
    out.append("\n5. SAME PERIOD, monthly data (maxDD on month-ends)")
    for c in df:
        a, d = nav_stats(df[c] / df[c].iloc[0]); out.append(f"  {c:40s} CAGR {a:6.1%}  maxDD {d:6.1%}")
    out.append(f"  monthly return correlation ETF vs N100: {mr.iloc[:, 0].corr(mr.iloc[:, 1]):.2f}")
    yr = df.resample("YE").last()
    yr = pd.concat([df.iloc[:1], yr]).pct_change().dropna(how="all")
    yr.index = yr.index.year; yr = yr[~yr.index.duplicated(keep="last")]
    out.append("\nCalendar years:")
    out.append(yr.map("{:+.0%}".format).to_string())

    # what does it hold now
    se = engine(P, CAND["lb"], CAND["skip"], CAND["mode"], CAND["absf"])
    t = len(P.index) - 1
    order = se.diversified(t, se.ranked(t), limit=10)
    out.append(f"\nRanking on {P.index[t].date()}: " + ", ".join(P.tickers[i] for i in order))

    txt = "\n".join(out)
    print(txt)
    open(f"{OUT}/checks.txt", "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
