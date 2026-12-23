"""
research/pit.py
---------------
Point-in-time Nifty 50 membership mask from data/universe_history/.

eligibility[date, ticker] = True when the ticker was an index member that day.
Membership before 2012-11-01 is assumed equal to the 2012-11-01 list.
Residual survivorship: members with no yfinance data (HDFC, CAIRN, IDFC,
JPASSOCIAT, RANBAXY, STER, TATAMTRDVR) simply cannot be selected.

Run:  python -m research.pit   (downloads master 'nifty50_pit', writes mask)
"""
import logging
from pathlib import Path

import pandas as pd

from research.data import MASTER_DIR, build_master, load_master, master_path

ROOT = Path(__file__).resolve().parent.parent
HIST = ROOT / "data" / "universe_history"
ELIG_PATH = MASTER_DIR / "nifty50_pit_eligibility.parquet"


def build_eligibility(index: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    base = [l.strip() for l in open(HIST / "nifty50_members_2012-11-01.txt") if l.strip()]
    ch = pd.read_csv(HIST / "nifty50_changes.csv", parse_dates=["effective_date"])
    ch = ch[ch["effective_date"] > "2012-11-01"].sort_values("effective_date")
    el = pd.DataFrame(False, index=index, columns=list(tickers))
    for t in base:
        if t in el:
            el[t] = True
    for _, r in ch.iterrows():
        d = r["effective_date"]
        if isinstance(r["added"], str) and r["added"] in el:
            el.loc[el.index >= d, r["added"]] = True
        if isinstance(r["removed"], str) and r["removed"] in el:
            el.loc[el.index >= d, r["removed"]] = False
    return el


def main():
    logging.basicConfig(level=logging.WARNING)
    if not master_path("nifty50_pit").exists():
        build_master("config/universes/nifty50_pit_superset.yaml", "nifty50_pit", benchmark="^NSEI")
    raw = load_master("nifty50_pit")
    tick = [t for t in raw["Close"].columns if t != "^NSEI"]
    el = build_eligibility(raw.index, tick)
    el.to_parquet(ELIG_PATH)
    n = el.sum(axis=1)
    print("tickers", len(tick), "members/day min/median/max", n.min(), n.median(), n.max())
    print(n.resample("YE").last().to_string())


if __name__ == "__main__":
    main()
