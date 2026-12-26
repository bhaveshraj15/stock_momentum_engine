import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np, pandas as pd, yfinance as yf
from sharegenius import load, prep, sim
f, c = load(), load("2015-06-30")
print("data", f["idx"][0].date(), f["idx"][-1].date(), "eligible with prices by year", pd.Series(f["E"].sum(1), f["idx"]).groupby(f["idx"].year).mean().round().astype(int).to_dict())
for r in ("dukan", "car", "swing", "boh1", "boh2", "breakout", "posi"):
    x, y = sim(f, r, end="2015-06-30")["nav"], sim(c, r)["nav"]; print(r, "look-ahead max diff", round(float((x / y - 1).abs().max()), 6))
for tk, st, his in (("HCLTECH.NS", "2025-06-28", "17 GTT, 7 fills, targets 2026-02-03 & 2026-10-23, avg 1425.30, 30 sh"), ("BANDHANBNK.NS", "2022-05-20", "24 GTT, 10 fills, 3 stops, 0 targets, 355 sh open"), ("RAJESHEXPO.NS", "2024-04-26", "0 GTT, 0 buys")):
    w = yf.download(tk, start="2019-06-01", end="2026-12-05", auto_adjust=False, progress=False)
    g = lambda k: w[k].set_axis([tk], axis=1)
    d = prep(g("Close"), g("Open"), g("High"), g("Low"), g("Close").notna())
    r = sim(d, "car", start=st, tax=False, cost=0., cap=1e8, fixed_amt=22000)
    print("\n", tk, "| his:", his, "\n mine: GTT", r["gtt"], "open", r["pos"]); [print("  ", l[0].date(), l[2], round(l[3])) for l in r["log"]]
