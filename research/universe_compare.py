"""
research/universe_compare.py
----------------------------
Same small-account weekly rule (12-1 momentum, sell when rank > 3 x top_n,
whole shares, Rs 50,000, 0.17%/side + Rs 10/order) on Nifty 50 / 100 / 500
current constituents.  All three universes are survivor-biased in the same
way, so the fair yardstick is the equal-weight basket of the SAME universe.

    python -m research.universe_compare
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from research.data import load_master
from research.signals import Panels, SignalEngine
from research.sim import PortConfig, ew_buy_hold, index_buy_hold, simulate
from weekly_picker import signal_config

UNIVERSES = {"nifty50_cur": "^NSEI", "nifty100_cur": "^CNX100", "nifty500_cur": "^CRSLDX"}
INDEXES = ["^NSEI", "^CNX100", "^CRSLDX", "^GDAXI"]
START = "2016-01-01"


def panels(name, bench):
    raw = load_master(name)
    drop = [t for t in INDEXES if t != bench]
    keep = ~raw.columns.get_level_values(1).isin(drop)
    return Panels(raw.loc[:, keep], benchmark=bench, rfr=0.065)


def run(P, top_n, rebalance="weekly", liq=None):
    cfg = replace(signal_config({}), rebalance=rebalance)
    se = SignalEngine(P, cfg)
    if liq is not None:                       # optional liquidity gate
        se.gate &= liq
    tl = se.timeline(start_row=0, max_len=max(3 * top_n, 35))
    pc = PortConfig(top_n=top_n, buffer=2 * top_n, weighting="drift", fees=0.0017,
                    fill="next_open", on_empty="cash", capital=50_000,
                    whole_shares=True, fee_fixed=10.0)
    s = int(P.index.searchsorted(pd.Timestamp(START))); e = len(P.index) - 1
    r = simulate(P, tl, s, e, pc, rfr=0.065, return_nav=True)
    nav = pd.Series(r["nav"], index=P.index[s:e + 1])
    return r, nav, s, e


def main():
    pd.set_option("display.width", 220)
    rows, yearly = [], {}
    for name, bench in UNIVERSES.items():
        P = panels(name, bench)
        s = int(P.index.searchsorted(pd.Timestamp(START))); e = len(P.index) - 1
        ew = ew_buy_hold(P, s, e, fee=0.0017, rfr=0.065, return_nav=True)
        ix = index_buy_hold(P, s, e, rfr=0.065)
        ewy = pd.Series(ew["nav"], index=P.index[s:e + 1]).resample("YE").last().pct_change()
        rows.append(dict(universe=name, top_n="EW basket", cagr=ew["cagr"], max_dd=ew["max_dd"]))
        rows.append(dict(universe=name, top_n=f"index {bench} (price)", cagr=ix["cagr"], max_dd=ix["max_dd"]))
        # liquidity: 63-day median traded value >= Rs 5 crore
        tv = pd.DataFrame(P.C * P.V).rolling(63, min_periods=40).median().to_numpy()
        liq = np.nan_to_num(tv) >= 5e7
        for tn in (8, 10, 12, 15):
            for lab, lq in (("", None), ("+liq", liq)) if name == "nifty500_cur" else (("", None),):
                r, nav, _, _ = run(P, tn, liq=lq)
                y = nav.resample("YE").last().pct_change()
                exy = (y - ewy).dropna()
                rows.append(dict(universe=name, top_n=f"{tn}{lab}", cagr=r["cagr"], max_dd=r["max_dd"],
                                 vol=r["vol"], trades_yr=r["trades_per_year"],
                                 fees_pct_yr=r["fees_per_year_pct"], avg_pos=r["avg_positions"],
                                 ex_vs_ew=r["cagr"] - ew["cagr"],
                                 yrs_beat_ew=f"{(exy > 0).sum()}/{len(exy)}"))
                yearly[f"{name[:-4]} {tn}{lab}"] = y
    df = pd.DataFrame(rows)
    fmt = {c: "{:.1%}".format for c in ["cagr", "max_dd", "vol", "fees_pct_yr", "ex_vs_ew"]}
    print(df.to_string(formatters=fmt, na_rep=""))
    print("\nCalendar-year returns (first year is from 2016-01-01):")
    yy = pd.DataFrame(yearly).dropna(how="all")
    yy.index = yy.index.year
    print(yy[[c for c in yy.columns if c.endswith(" 10") or c.endswith(" 10+liq")]].map("{:+.0%}".format).to_string())


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Point-in-time proxy: at each date, the top-K names of the Nifty 500 pool by
# 126-day median traded value (uses only past data).  Validated against the
# true PIT Nifty 50 (research/pit.py) before being trusted for K = 100 / 200.
# ---------------------------------------------------------------------------

def liquidity_universe(P, k, window=126):
    tv = pd.DataFrame(P.C * P.V).rolling(window, min_periods=window // 2).median()
    rk = tv.rank(axis=1, ascending=False, method="first").to_numpy()
    return np.nan_to_num(rk, nan=1e9) <= k


def proxy_main():
    pd.set_option("display.width", 220)
    rows = []
    # truth: real point-in-time Nifty 50
    raw = load_master("nifty50_pit")
    el = pd.read_parquet("data/master/nifty50_pit_eligibility.parquet")
    P = Panels(raw, benchmark="^NSEI", eligibility=el, rfr=0.065)
    for tn in (8, 10):
        cfg = signal_config({})
        r, nav, s, e = run(P, tn)
        ew = ew_buy_hold(P, s, e, fee=0.0017)
        rows.append(dict(universe="TRUE PIT Nifty 50", top_n=tn, cagr=r["cagr"], max_dd=r["max_dd"],
                         ew_cagr=ew["cagr"], trades_yr=r["trades_per_year"]))
    P = panels("nifty500_cur", "^CRSLDX")
    for k in (50, 100, 200):
        P.elig = liquidity_universe(P, k)
        for tn in (8, 10, 15):
            r, nav, s, e = run(P, tn)
            ew = ew_buy_hold(P, s, e, fee=0.0017)
            rows.append(dict(universe=f"proxy top-{k} by traded value", top_n=tn, cagr=r["cagr"],
                             max_dd=r["max_dd"], ew_cagr=ew["cagr"], trades_yr=r["trades_per_year"]))
    df = pd.DataFrame(rows)
    print(df.to_string(formatters={c: "{:.1%}".format for c in ["cagr", "max_dd", "ew_cagr"]}))
