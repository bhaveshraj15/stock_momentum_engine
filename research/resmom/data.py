"""Daily prices for every stock that was ever in the Nifty 500/100/50 (since 2006).

    python -m research.resmom.data          # download / refresh -> data/master/resmom_prices.parquet

Prices: yfinance auto_adjust (splits + dividends), Open/Close/Volume, from 2005.
Benchmarks: ^NSEI (Nifty 50), ^CNX100 (Nifty 100), ^CRSLDX (Nifty 500).
Stocks with no yfinance data (delisted, merged, renamed without a record) are listed in
data/master/resmom_missing.csv: they stay in the index membership but cannot be bought,
which is reported as a bias.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from research.resmom.universe import ROOT, all_symbols

OUT = ROOT / "data" / "master" / "resmom_prices.parquet"
MISS = ROOT / "data" / "master" / "resmom_missing.csv"
BENCH = ["^NSEI", "^CNX100", "^CRSLDX"]


def download(tickers, start="2005-01-01", chunk=80):
    import yfinance as yf
    parts = []
    for i in range(0, len(tickers), chunk):
        t = tickers[i:i + chunk]
        d = yf.download(t, start=start, auto_adjust=True, progress=False, threads=True, group_by="column")
        if d.empty:
            continue
        d = d[["Open", "Close", "Volume"]]
        parts.append(d)
        print(f"  {i + len(t)}/{len(tickers)}", flush=True)
    return pd.concat(parts, axis=1)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Blank out obviously broken prints: zero/negative prices and single-day spikes that revert."""
    c = raw["Close"].where(raw["Close"] > 0)
    o = raw["Open"].where(raw["Open"] > 0)
    r = c / c.ffill().shift(1)
    nxt = c.bfill().shift(-1) / c
    spike = ((r > 2.5) & (nxt < 0.45)) | ((r < 0.4) & (nxt > 2.2))
    c = c.mask(spike)
    o = o.mask(spike | ((o / c - 1).abs() > 0.25))
    return pd.concat({"Open": o, "Close": c, "Volume": raw["Volume"]}, axis=1)


def drop_unfinished(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop days without a final close (a run during market hours, or Yahoo not yet updated):
    fewer than half as many closes as the median of the previous 20 days."""
    n = raw["Close"].notna().sum(axis=1)
    ref = n.rolling(20, min_periods=5).median().shift(1)
    partial = n < 0.5 * ref
    if partial.any():
        print("dropping unfinished days:", [str(d.date()) for d in n.index[partial]])
    return raw[~partial]


def build():
    syms = sorted(all_symbols())
    tick = [s + ".NS" for s in syms]
    print(f"{len(tick)} stocks + {len(BENCH)} benchmarks")
    raw = download(tick + BENCH)
    raw = raw.loc[:, ~raw.columns.duplicated()]
    raw = raw.dropna(how="all")
    raw = drop_unfinished(raw)
    have = raw["Close"].notna().sum()
    missing = [t for t in tick if have.get(t, 0) < 20]
    OUT.parent.mkdir(parents=True, exist_ok=True)  # data/master is gitignored, so absent on CI
    pd.Series(missing, name="ticker").to_csv(MISS, index=False)
    keep = [t for t in tick + BENCH if t not in missing]
    raw = pd.concat({f: raw[f].reindex(columns=keep) for f in ("Open", "Close", "Volume")}, axis=1)
    raw = clean(raw)
    raw.to_parquet(OUT)
    print(f"saved {OUT.name}: {raw.shape[0]} days, {len(keep)} series; {len(missing)} with no data")
    return raw


if __name__ == "__main__":
    build()
