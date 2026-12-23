"""
research/data.py
----------------
One download per universe → data/master/<name>.parquet.

Every research run slices this single frame in memory, so rolling windows never
hit the per-(start,end) parquet cache in data/fetcher.py (which would re-download
for every window and race between worker processes).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

MASTER_DIR = Path(__file__).resolve().parent.parent / "data" / "master"


def master_path(name: str) -> Path:
    return MASTER_DIR / f"{name}.parquet"


def build_master(
    universe_yaml: str | Path,
    name: str,
    benchmark: Optional[str] = None,
    extra: Iterable[str] = (),
    start: str = "2009-01-01",
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Download the whole universe (+ benchmark) once and save it."""
    from data.fetcher import Fetcher
    from data.loader import UniverseLoader

    tickers: List[str] = list(UniverseLoader(universe_yaml).get_tickers()) + list(extra)
    if benchmark:
        tickers.append(benchmark)
    tickers = list(dict.fromkeys(tickers))
    end = end or (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    df = Fetcher(cache_dir=None).fetch(tickers, start=start, end=end)
    got = set(df.columns.get_level_values(1))
    missing = [t for t in tickers if t not in got]
    if missing:
        logger.warning("%s: no data for %s", name, missing)
    MASTER_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(master_path(name))
    logger.info("Saved master %s: %s rows, %d tickers", name, len(df), len(got))
    return df


# Verified one-day level steps in yfinance "adjusted" closes that are NOT real
# returns (unadjusted splits / demergers). Each was checked to be a persistent
# step (no reversal) on a known corporate-action date or an impossible move.
PRICE_ARTIFACTS = [
    ("NESTLEIND.NS", "2010-01-08"),  # -76% step, unadjusted split
    ("BOSCHLTD.NS", "2011-06-23"), ("BOSCHLTD.NS", "2022-07-14"),
    ("BOSCHLTD.NS", "2023-07-14"), ("BOSCHLTD.NS", "2025-07-29"),  # +30-43% steps
    ("TMPV.NS", "2025-10-14"),       # Tata Motors CV demerger (-40%)
    ("TRENT.NS", "2026-01-01"),      # -33% persistent step
    ("VEDL.NS", "2026-04-30"),       # Vedanta demerger (-65%)
    # Nifty 500 scan 2026-12-23 (persistent steps / bad-tick pairs; real moves
    # such as YESBANK Mar-2020 and PNB Oct-2017 are deliberately NOT listed)
    ("WHIRLPOOL.NS", "2010-01-08"), ("ABBOTINDIA.NS", "2010-01-08"),
    ("JSL.NS", "2015-11-19"), ("J&KBANK.NS", "2017-02-27"),
    ("ABREL.NS", "2019-10-11"), ("PATANJALI.NS", "2020-01-27"),
    ("INDIAMART.NS", "2019-10-27"), ("INDIAMART.NS", "2019-10-29"),
    ("INDIAMART.NS", "2020-11-14"), ("INDIAMART.NS", "2020-11-17"),
    ("CGCL.NS", "2024-01-01"), ("GPIL.NS", "2024-01-01"), ("MOTILALOFS.NS", "2024-01-01"),
    ("HEGAM.NS", "2026-09-07"),
]


def patch_artifacts(df: pd.DataFrame, artifacts=PRICE_ARTIFACTS) -> pd.DataFrame:
    """Back-adjust prices before each artifact date so that day's return is 0."""
    df = df.copy()
    have = set(df.columns.get_level_values(1))
    for t, d in artifacts:
        if t not in have:
            continue
        d = pd.Timestamp(d)
        c = df[("Close", t)]
        prev = c[c.index < d].dropna()
        cur = c[c.index >= d].dropna()
        if prev.empty or cur.empty:
            continue
        f = cur.iloc[0] / prev.iloc[-1]
        before = df.index < d
        for fld in ("Open", "High", "Low", "Close"):
            if (fld, t) in df.columns:
                df.loc[before, (fld, t)] *= f
        if ("Volume", t) in df.columns:
            df.loc[before, ("Volume", t)] /= f
    return df


def load_master(name: str, patch: bool = True) -> pd.DataFrame:
    df = pd.read_parquet(master_path(name))
    return patch_artifacts(df) if patch else df
