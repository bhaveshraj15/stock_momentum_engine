"""
research/score_modes.py
-----------------------
Same small-account weekly rule as weekly_picker.py (hold top_n, sell when rank
> 3*top_n, whole shares, costs), changing ONLY the ranking score:

  returns : 12-1 total return                         (current picker)
  sharpe  : (sum of daily returns - rf) / (std * sqrt(L))
  sortino : (sum of daily returns - rf) / (downside dev * sqrt(L))
  voladj  : 12-1 return / annualised volatility

Each score is tried on a single 12-month lookback and on the old pipeline's
blend of 3/6/9/12 months.  Test sets:
  A  Nifty 50 true point-in-time members, 2016-now, Rs 50,000
  B  DAX 40 current list, 2016-now, EUR 500
  C  India top-50 / top-100 liquidity proxy, 2005-now, Rs 50,000
  D  DAX 40 current list, 2001-now, EUR 500

    python -m research.score_modes
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from research.data import load_master, patch_artifacts
from research.long_history import auto_artifacts
from research.signals import Panels, SignalEngine
from research.sim import PortConfig, simulate
from research.universe_compare import liquidity_universe
from weekly_picker import signal_config

MODES = ["returns", "sharpe", "sortino", "voladj"]
LOOKBACKS = {"12m": (12,), "3/6/9/12m": (3, 6, 9, 12)}


def stats(nav: pd.Series, rfr: float) -> dict:
    r = nav.pct_change().dropna()
    n = (nav.index[-1] - nav.index[0]).days / 365.25
    drf = (1 + rfr) ** (1 / 252) - 1
    ex = r - drf
    down = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(252)
    yr = nav.resample("YE").last()
    yr = pd.concat([nav.iloc[:1], yr]).pct_change().dropna()
    blocks = {}
    for a in range(nav.index[0].year // 5 * 5, nav.index[-1].year + 1, 5):
        sl = nav.loc[str(a):str(a + 4)]
        if len(sl) > 200:
            yrs = (sl.index[-1] - sl.index[0]).days / 365.25
            blocks[f"{sl.index[0].year}-{sl.index[-1].year % 100:02d}"] = (sl.iloc[-1] / sl.iloc[0]) ** (1 / yrs) - 1
    return {"CAGR": (nav.iloc[-1] / nav.iloc[0]) ** (1 / n) - 1,
            "maxDD": (nav / nav.cummax() - 1).min(),
            "worst_yr": yr.min(),
            "Sharpe": ex.mean() * 252 / (r.std() * np.sqrt(252)),
            "Sortino": ex.mean() * 252 / down,
            **blocks}


def run_set(label, P, top_n, start, cap, fee_pct, fee_fix, rfr, rows):
    s = int(P.index.searchsorted(pd.Timestamp(start))); e = len(P.index) - 1
    pc = PortConfig(top_n=top_n, buffer=2 * top_n, weighting="drift", fees=fee_pct, fill="next_open",
                    on_empty="cash", capital=cap, whole_shares=True, fee_fixed=fee_fix)
    b = P.bench.iloc[s:e + 1]
    rows.append({"set": label, "score": "index (price)" if label.startswith(("A", "C")) else "index (TR)",
                 "lookback": "", "trades/yr": np.nan, **stats(b / b.iloc[0], rfr)})
    for lbn, lb in LOOKBACKS.items():
        for mode in MODES:
            cfg = replace(signal_config({}), lookbacks=lb, mode=mode, require_all_lookbacks=False)
            tl = SignalEngine(P, cfg).timeline(start_row=0, max_len=max(3 * top_n, 35))
            r = simulate(P, tl, s, e, pc, rfr=rfr, return_nav=True)
            nav = pd.Series(r["nav"], index=P.index[s:e + 1])
            rows.append({"set": label, "score": mode, "lookback": lbn,
                         "trades/yr": r["trades_per_year"], **stats(nav, rfr)})
            print(f"  {label:28s} {lbn:10s} {mode:8s} CAGR {rows[-1]['CAGR']:.1%} DD {rows[-1]['maxDD']:.0%}",
                  flush=True)


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    rows: list = []

    # A: true PIT Nifty 50
    raw = load_master("nifty50_pit")
    el = pd.read_parquet("data/master/nifty50_pit_eligibility.parquet")
    P = Panels(raw, benchmark="^NSEI", eligibility=el, rfr=0.065)
    run_set("A Nifty50 PIT hold 8", P, 8, "2016-01-01", 50_000, 0.0017, 10.0, 0.065, rows)

    # B + D: DAX
    raw = load_master("dax40_long").astype(float)
    raw = patch_artifacts(raw, auto_artifacts(raw))
    P = Panels(raw, benchmark="^GDAXI", rfr=0.025)
    run_set("B DAX hold 4 2016-", P, 4, "2016-01-01", 500, 0.001, 1.0, 0.025, rows)
    run_set("D DAX hold 4 2001-", P, 4, "2001-01-01", 500, 0.001, 1.0, 0.025, rows)

    # C: India long proxy
    raw = load_master("nifty500_long")
    raw = raw.loc[:, ~raw.columns.get_level_values(1).isin(["^NSEI"])].astype(float)
    raw = patch_artifacts(raw)
    raw = patch_artifacts(raw, auto_artifacts(raw))
    P = Panels(raw, benchmark="^BSESN", rfr=0.065)
    for k, tn in ((50, 8), (100, 10)):
        P.elig = liquidity_universe(P, k)
        run_set(f"C India top{k} hold {tn} 2005-", P, tn, "2005-01-01", 50_000, 0.0017, 10.0, 0.065, rows)

    df = pd.DataFrame(rows)
    pct = [c for c in df.columns if c not in ("set", "score", "lookback", "trades/yr", "Sharpe", "Sortino")]
    out = df.copy()
    for c in pct:
        out[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.1%}")
    for c in ("Sharpe", "Sortino"):
        out[c] = df[c].map("{:.2f}".format)
    out["trades/yr"] = df["trades/yr"].map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
    txt = []
    for st, g in out.groupby("set", sort=False):
        g = g.dropna(axis=1, how="all").loc[:, lambda d: (d != "").any()]
        txt.append(f"\n==== {st} ====\n" + g.drop(columns="set").to_string(index=False))
    report = "\n".join(txt)
    print(report)
    with open("output/small_capital/score_modes.txt", "w", encoding="utf-8") as f:
        f.write(__doc__ + "\n" + report + "\n")
    df.to_csv("output/small_capital/score_modes.csv", index=False)


if __name__ == "__main__":
    main()
