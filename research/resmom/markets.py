"""Markets residual momentum can trade: prices, membership, account and cost settings.

    n50 / n100 / n500  Nifty stocks, point-in-time membership (universe.py), Rs 50,000, whole shares
    etf                the 19 Indian-listed asset-class ETFs (research/etf_data.py sleeves), Rs 50,000
    dax                current DAX 40 stocks, EUR 500, fractional shares (e.g. Trade Republic)

ETF and DAX membership is today's list (the DAX list is survivor-biased in backtests; the ETF
list is fixed by design).
"""
from __future__ import annotations

import pandas as pd
import yaml

from research.resmom.engine import plain_scores, residual_scores
from research.resmom.universe import ROOT, current_symbol, eligibility

MASTER = ROOT / "data" / "master"
NIFTY_PRICES = MASTER / "resmom_prices.parquet"
ETF_PRICES = MASTER / "etf_sleeves.parquet"
DAX_PRICES = MASTER / "resmom_dax.parquet"
DAX_LIST = ROOT / "config" / "universes" / "dax40_2026-12.yaml"
ETF_PORTFOLIO = ROOT / "config" / "portfolios" / "etf_50k.yaml"

INR = dict(ccy="INR", capital=50_000.0, pct=0.0017, fixed=10.0, whole=True, cash_rate=0.06)
MARKETS = {
    "n50": dict(name="Nifty 50", kind="pit", index="^NSEI", start="2013-01-01", **INR),
    "n100": dict(name="Nifty 100", kind="pit", index="^CNX100", start="2007-01-01", **INR),
    "n500": dict(name="Nifty 500", kind="pit", index="^CRSLDX", start="2007-01-01", **INR),
    "etf": dict(name="India-listed ETFs", kind="etf", index=None, start="2007-01-01",
                **{**INR, "pct": 0.001}),
    "dax": dict(name="DAX 40", kind="dax", index="^GDAXI", start="2007-01-01", ccy="EUR", capital=500.0,
                pct=0.001, fixed=1.0, whole=False, cash_rate=0.015),
}
COST_KEYS = ("capital", "pct", "fixed", "whole", "cash_rate")

_CACHE: dict = {}


def costs(market: str) -> dict:
    return {k: MARKETS[market][k] for k in COST_KEYS}


def etf_map() -> dict:
    """Sleeve -> tradable NSE ETF ticker, from the ETF portfolio config."""
    return yaml.safe_load(ETF_PORTFOLIO.read_text())["etf_map"]


def nifty_industries() -> dict:
    ind = {}
    for kind in ("n500", "n100", "next50"):
        for f in sorted((ROOT / "data/universe_history/snapshots").glob(f"{kind}_*.csv")):
            df = pd.read_csv(f)
            if "Industry" not in df.columns:
                continue
            for s, i in zip(df.Symbol.astype(str), df.Industry.astype(str)):
                ind[current_symbol(s) + ".NS"] = i.strip().upper()
    return ind


def refresh(market: str) -> None:
    """Download fresh prices for a market (overwrites its parquet file)."""
    kind = MARKETS[market]["kind"]
    MASTER.mkdir(parents=True, exist_ok=True)
    if kind == "pit":
        from research.resmom.data import build
        build()
    elif kind == "etf":
        from research.etf_data import build
        build().to_parquet(ETF_PRICES)
    elif kind == "dax":
        from research.resmom.data import clean, download, drop_unfinished
        tick = yaml.safe_load(DAX_LIST.read_text())["tickers"] + ["^GDAXI"]
        raw = download(tick)
        raw = raw.loc[:, ~raw.columns.duplicated()].dropna(how="all")
        raw = clean(drop_unfinished(raw))
        raw.to_parquet(DAX_PRICES)
    _CACHE.pop(market, None)


def load(market: str) -> dict:
    """close/open/elig frames, market index, industry map and both scores."""
    if market in _CACHE:
        return _CACHE[market]
    m = MARKETS[market]
    if m["kind"] == "pit":
        raw = pd.read_parquet(NIFTY_PRICES)
        close, open_ = raw["Close"], raw["Open"]
        stocks = [c for c in close.columns if not c.startswith("^")]
        el = eligibility(market, close.index, stocks) & close[stocks].notna()
        keep = el.any()[lambda x: x].index
        d = dict(close=close[keep], open=open_[keep], elig=el[keep],
                 index=close[m["index"]] if m["index"] in close else close["^NSEI"],
                 industry=nifty_industries())
    elif m["kind"] == "etf":
        raw = pd.read_parquet(ETF_PRICES)
        sleeves = [c for c in raw["Close"].columns if not c.startswith("^") and c in etf_map()]
        close, open_ = raw["Close"][sleeves], raw["Open"][sleeves]
        el = close.notna()
        ew = close.pct_change(fill_method=None).where(el.shift(1, fill_value=False)).mean(axis=1).fillna(0)
        d = dict(close=close, open=open_, elig=el, index=(1 + ew).cumprod(), industry={})
    else:
        path = DAX_PRICES if DAX_PRICES.exists() else MASTER / "dax40_long.parquet"
        raw = pd.read_parquet(path)
        tick = [t for t in yaml.safe_load(DAX_LIST.read_text())["tickers"] if t in raw["Close"].columns]
        close, open_ = raw["Close"][tick], raw["Open"][tick]
        d = dict(close=close, open=open_, elig=close.notna(), index=raw["Close"]["^GDAXI"], industry={})
    d["score_residual"] = residual_scores(d["close"], d["elig"])[0]
    d["score_plain"] = plain_scores(d["close"])
    _CACHE[market] = d
    return d
