"""
research/long_history.py
------------------------
The small-account weekly rule over the longest history yfinance has.

India : 2005-now, universe = top-K of the current Nifty 500 pool by 126-day
        median traded value at each date (point-in-time proxy validated on the
        real Nifty 50 in research/universe_compare.py), benchmark Sensex
        (^BSESN, price index; ^NSEI only starts 2007-09).
DAX   : 2001-now, current DAX 40 list (survivor-biased; no wider pool).

Old yfinance data has unadjusted splits: one-day moves > +60% / < -45% that
do not reverse within 5 days are back-adjusted automatically (listed in the
output); one-day spikes that do reverse are patched on both days.

    python -m research.long_history
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from research.data import load_master, patch_artifacts
from research.signals import Panels, SignalEngine
from research.sim import PortConfig, ew_buy_hold, index_buy_hold, simulate
from research.universe_compare import liquidity_universe
from weekly_picker import signal_config


def auto_artifacts(raw, up=0.60, down=-0.45):
    c = raw["Close"]
    r = c.pct_change(fill_method=None)
    found = []
    for t in c.columns:
        if t.startswith("^"):
            continue
        s = r[t]
        for d in s.index[(s > up) | (s < down)]:
            found.append((t, str(d.date())))
    return found


def run(P, top_n, start, cap, fee_pct, fee_fix, rfr):
    cfg = signal_config({})
    se = SignalEngine(P, cfg)
    tl = se.timeline(start_row=0, max_len=max(3 * top_n, 35))
    pc = PortConfig(top_n=top_n, buffer=2 * top_n, weighting="drift", fees=fee_pct, fill="next_open",
                    on_empty="cash", capital=cap, whole_shares=True, fee_fixed=fee_fix)
    s = int(P.index.searchsorted(pd.Timestamp(start))); e = len(P.index) - 1
    r = simulate(P, tl, s, e, pc, rfr=rfr, return_nav=True)
    return r, pd.Series(r["nav"], index=P.index[s:e + 1]), s, e


def summarise(label, navs: dict):
    yr = pd.DataFrame({k: v.resample("YE").last() for k, v in navs.items()})
    first = pd.DataFrame({k: v.iloc[:1] for k, v in navs.items()})
    yr = pd.concat([first, yr]).pct_change().dropna(how="all")
    yr.index = yr.index.year
    yr = yr[~yr.index.duplicated(keep="last")]
    out = {}
    for k, v in navs.items():
        n = (v.index[-1] - v.index[0]).days / 365.25
        out[k] = {"CAGR": (v.iloc[-1] / v.iloc[0]) ** (1 / n) - 1,
                  "maxDD": (v / v.cummax() - 1).min(),
                  "worst yr": yr[k].min()}
    print(f"\n==== {label}  {v.index[0].date()} -> {v.index[-1].date()} ====")
    print(pd.DataFrame(out).T.map("{:.1%}".format).to_string())
    dec = {}
    for a in range(yr.index.min() // 5 * 5, yr.index.max() + 1, 5):
        sl = yr.loc[a:a + 4]
        if len(sl):
            dec[f"{sl.index.min()}-{sl.index.max()}"] = ((1 + sl).prod() ** (1 / len(sl)) - 1)
    print("\nPer 5-year block (CAGR):")
    print(pd.DataFrame(dec).T.map("{:.1%}".format).to_string())
    print("\nCalendar years:")
    print(yr.map("{:+.0%}".format).to_string())
    return yr


def main():
    pd.set_option("display.width", 200)
    # ---------------- India
    raw = load_master("nifty500_long")
    raw = raw.loc[:, ~raw.columns.get_level_values(1).isin(["^NSEI"])].astype(float)
    raw = patch_artifacts(raw)
    arts = auto_artifacts(raw)
    print("India auto-patched one-day steps:", len(arts)); print(arts)
    raw = patch_artifacts(raw, arts)
    P = Panels(raw, benchmark="^BSESN", rfr=0.065)
    start = "2005-01-01"
    navs = {}
    for k, tn in ((50, 8), (100, 10)):
        P.elig = liquidity_universe(P, k)
        r, nav, s, e = run(P, tn, start, 50_000, 0.0017, 10.0, 0.065)
        navs[f"top{k} rule hold {tn}"] = nav
        ew = ew_buy_hold(P, s, e, fee=0.0017, return_nav=True)
        navs[f"top{k} EW buy&hold"] = pd.Series(ew["nav"], index=nav.index)
        print(f"top{k}: trades/yr {r['trades_per_year']:.0f}, fees {r['fees_per_year_pct']:.2%}/yr, cash days {r['pct_cash_days']:.0%}")
    b = P.bench.iloc[s:e + 1]
    navs["Sensex (price)"] = b / b.iloc[0]
    summarise("INDIA (Rs 50,000, whole shares, costs)", navs)

    # ---------------- DAX
    raw = load_master("dax40_long").astype(float)
    arts = auto_artifacts(raw)
    print("\nDAX auto-patched one-day steps:", len(arts)); print(arts)
    raw = patch_artifacts(raw, arts)
    P = Panels(raw, benchmark="^GDAXI", rfr=0.025)
    navs = {}
    for tn in (4, 5):
        r, nav, s, e = run(P, tn, "2001-01-01", 500, 0.001, 1.0, 0.025)
        navs[f"rule hold {tn}"] = nav
        print(f"DAX hold {tn}: trades/yr {r['trades_per_year']:.0f}, fees {r['fees_per_year_pct']:.2%}/yr")
    ew = ew_buy_hold(P, s, e, fee=0.001, return_nav=True)
    navs["EW buy&hold (current list)"] = pd.Series(ew["nav"], index=nav.index)
    b = P.bench.iloc[s:e + 1]
    navs["DAX index (TR)"] = b / b.iloc[0]
    summarise("DAX (EUR 500, whole shares, costs; SURVIVOR list)", navs)


if __name__ == "__main__":
    main()
