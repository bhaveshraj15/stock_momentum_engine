"""
research/etf_rotation.py
------------------------
Weekly momentum rotation, Rs 50,000, whole shares, 0.1%/side + Rs 10/order,
idle cash earns 6%/yr (liquid ETF).  The SAME rule grid is run on

  etf     : 19 asset-class sleeves (research/etf_data.py), 2006-now
  n100    : Nifty 100 stocks, point-in-time proxy = top-100 of the Nifty 500
            pool by traded value (research/universe_compare.py), 2006-now
            (costs 0.17%/side + Rs 10)

Grid (signal x portfolio):
  lookback months  3 | 6 | 12 | 3+6 | 6+12 | 3+6+12
  skip last month  no | yes
  score            returns | sharpe
  absolute filter  none | each lookback return > cash | 12m return > cash
  hold top_n       etf 1,2,3,4      n100 5,8,10,12
  sell when rank > top_n x 1 | 2 | 3

Robust score (objective "most money, least drawdown"):
  score = 0.5*median + 0.5*25th-percentile of (CAGR - 0.5*|maxDD|)
          over 19 rolling 3-year windows (2006-08 ... 2024-26)
Walk-forward: each calendar year use the config with the best score over the
previous 5 years of windows only (no look-ahead), chain the yearly returns.

    python -m research.etf_rotation --set etf
    python -m research.etf_rotation --set n100
    python -m research.etf_rotation --report
"""
from __future__ import annotations

import argparse
import itertools
import os
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from research.data import load_master, patch_artifacts
from research.signals import Panels, SignalConfig, SignalEngine
from research.sim import PortConfig, simulate

OUT = "output/small_capital/rotation"
START = "2006-01-01"
CASH = 0.06
LOOKBACKS = [(3,), (6,), (12,), (3, 6), (6, 12), (3, 6, 12)]
SETS = {
    "etf":  dict(top=[1, 2, 3, 4], fees=0.001, fix=10.0),
    "n100": dict(top=[5, 8, 10, 12], fees=0.0017, fix=10.0),
}
_G: dict = {}


def load_set(name):
    if name == "etf":
        raw = pd.read_parquet("data/master/etf_sleeves.parquet")
        P = Panels(raw, benchmark="^BSESN", rfr=0.065)
    else:
        from research.long_history import auto_artifacts
        from research.universe_compare import liquidity_universe
        raw = load_master("nifty500_long")
        raw = raw.loc[:, ~raw.columns.get_level_values(1).isin(["^NSEI"])].astype(float)
        raw = patch_artifacts(raw)
        raw = patch_artifacts(raw, auto_artifacts(raw))
        P = Panels(raw, benchmark="^BSESN", rfr=0.065)
        P.elig = liquidity_universe(P, 100)
    return P


def signals():
    out = []
    for lb, skip, mode, absf in itertools.product(LOOKBACKS, [0, 21], ["returns", "sharpe"],
                                                  ["none", "each", "12m"]):
        out.append((lb, skip, mode, absf))
    return out


def engine(P, lb, skip, mode, absf):
    cfg = SignalConfig(lookbacks=lb, mode=mode, skip_days=skip, use_trend_gate=False,
                       use_minret_gate=False, volume_confirm=False, volume_weight=0.0,
                       require_all_lookbacks=True, diversify=True, div_threshold=0.85,
                       div_window=126, rebalance="weekly")
    se = SignalEngine(P, cfg)
    if absf == "each":
        for m in lb:
            L = 21 * m
            hurdle = (1 + CASH) ** (L / 252) - 1
            with np.errstate(invalid="ignore"):
                se.gate &= P.ret(skip, L) > hurdle
    elif absf == "12m":
        with np.errstate(invalid="ignore"):
            se.gate &= P.ret(0, 252) > CASH
    return se


def windows(idx):
    out = []
    for y in range(int(START[:4]), idx[-1].year - 1):
        s = int(idx.searchsorted(pd.Timestamp(f"{y}-01-01")))
        e = int(idx.searchsorted(pd.Timestamp(f"{y + 3}-01-01"))) - 1
        e = min(e, len(idx) - 1)
        out.append((y, s, e))
    return out


def nav_stats(nav):
    n = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / n) - 1
    dd = (nav / nav.cummax() - 1).min()
    return cagr, dd


def _init(name):
    _G["P"] = load_set(name)
    _G["name"] = name


def _work(sig):
    P, name = _G["P"], _G["name"]
    st = SETS[name]
    se = engine(P, *sig)
    tl = se.timeline(start_row=0, max_len=40)
    s0 = int(P.index.searchsorted(pd.Timestamp(START))); e0 = len(P.index) - 1
    wins = windows(P.index)
    rows, navs = [], {}
    for tn, mult in itertools.product(st["top"], [1, 2, 3]):
        pc = PortConfig(top_n=tn, buffer=tn * (mult - 1), weighting="drift", fees=st["fees"],
                        fill="next_open", on_empty="cash", capital=50_000, whole_shares=True,
                        fee_fixed=st["fix"], cash_rate=CASH)
        r = simulate(P, tl, s0, e0, pc, rfr=0.065, return_nav=True)
        nav = pd.Series(r["nav"], index=P.index[s0:e0 + 1])
        row = dict(lookback="+".join(map(str, sig[0])), skip=sig[1], score=sig[2], absf=sig[3],
                   top_n=tn, sell_rank=tn * mult, cagr=nav_stats(nav)[0], maxdd=nav_stats(nav)[1],
                   sharpe=r["sharpe"], trades_yr=r["trades_per_year"], fees_yr=r["fees_per_year_pct"],
                   cash_days=r["pct_cash_days"])
        for y, s, e in wins:
            c, d = nav_stats(nav.iloc[s - s0:e - s0 + 1])
            row[f"w{y}_c"] = c; row[f"w{y}_d"] = d
        rows.append(row)
        key = f"{row['lookback']}|{sig[1]}|{sig[2]}|{sig[3]}|{tn}|{tn * mult}"
        navs[key] = nav.resample("ME").last()
    return rows, navs


def run(name):
    os.makedirs(OUT, exist_ok=True)
    sigs = signals()
    with Pool(min(15, os.cpu_count() or 4), initializer=_init, initargs=(name,)) as pool:
        res = pool.map(_work, sigs, chunksize=1)
    rows = [r for rr, _ in res for r in rr]
    navs = {k: v for _, nn in res for k, v in nn.items()}
    df = pd.DataFrame(rows)
    df.to_parquet(f"{OUT}/{name}_grid.parquet")
    pd.DataFrame(navs).to_parquet(f"{OUT}/{name}_navs.parquet")
    print(name, len(df), "configs done")


def key_of(r):
    return f"{r['lookback']}|{r['skip']}|{r['score']}|{r['absf']}|{r['top_n']}|{r['sell_rank']}"


def score(df, years):
    v = np.column_stack([df[f"w{y}_c"] - 0.5 * df[f"w{y}_d"].abs() for y in years])
    return 0.5 * np.median(v, axis=1) + 0.5 * np.percentile(v, 25, axis=1)


def report(name, out):
    df = pd.read_parquet(f"{OUT}/{name}_grid.parquet")
    navs = pd.read_parquet(f"{OUT}/{name}_navs.parquet")
    years = sorted(int(c[1:5]) for c in df.columns if c.startswith("w") and c.endswith("_c"))
    df["rscore"] = score(df, years)
    df["win_c_med"] = df[[f"w{y}_c" for y in years]].median(axis=1)
    df["win_c_p25"] = df[[f"w{y}_c" for y in years]].quantile(0.25, axis=1)
    df["win_d_worst"] = df[[f"w{y}_d" for y in years]].min(axis=1)
    p = lambda x: f"{x:.1%}"
    cols = ["lookback", "skip", "score", "absf", "top_n", "sell_rank", "cagr", "maxdd", "sharpe",
            "win_c_med", "win_c_p25", "trades_yr", "fees_yr", "cash_days"]
    out.append(f"\n\n########## {name.upper()}  ({len(df)} configs, {START[:4]}-now) ##########")
    out.append("\nMarginal effect (median robust score by setting):")
    for ax in ["lookback", "skip", "score", "absf", "top_n", "sell_rank"]:
        out.append(f"  {ax:10s} " + ", ".join(f"{k}: {v:+.3f}" for k, v in
                                                df.groupby(ax)["rscore"].median().items()))
    top = df.sort_values("rscore", ascending=False).head(15)[cols + ["rscore"]]
    fm = {c: p for c in ["cagr", "maxdd", "win_c_med", "win_c_p25", "fees_yr", "cash_days"]}
    out.append("\nTop 15 by robust score:")
    out.append(top.to_string(index=False, formatters={**fm, "sharpe": "{:.2f}".format,
                                                      "trades_yr": "{:.0f}".format, "rscore": "{:.3f}".format}))
    # walk-forward
    wf = []
    for Y in range(START_WF, pd.Timestamp.today().year + 1):
        tr = [y for y in years if Y - 5 <= y and y + 3 <= Y]
        if not tr:
            continue
        best = df.iloc[int(np.argmax(score(df, tr)))]
        k = key_of(best)
        s = navs[k]
        prev = s[s.index < f"{Y}-01-01"]
        cur = s[(s.index >= f"{Y}-01-01") & (s.index < f"{Y + 1}-01-01")]
        if len(prev) and len(cur):
            wf.append((Y, cur.iloc[-1] / prev.iloc[-1] - 1, k))
    w = pd.DataFrame(wf, columns=["year", "ret", "config"]).set_index("year")
    navw = (1 + w["ret"]).cumprod()
    n = len(w)
    cg = navw.iloc[-1] ** (1 / n) - 1
    out.append(f"\nWalk-forward {w.index[0]}-{w.index[-1]} (config chosen on prior 5 yrs only):"
               f" CAGR {cg:.1%}, worst year {w['ret'].min():.1%}")
    out.append(w.assign(ret=w["ret"].map(p)).to_string())
    return df, navs, w


START_WF = 2011


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS))
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.set:
        run(a.set)
    if a.report:
        pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
        out = [__doc__]
        for name in SETS:
            if os.path.exists(f"{OUT}/{name}_grid.parquet"):
                report(name, out)
        txt = "\n".join(out)
        print(txt)
        open(f"{OUT}/report.txt", "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
