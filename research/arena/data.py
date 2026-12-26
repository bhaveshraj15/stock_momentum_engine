"""Cleaned prices and causal signals for the strategy lab.

    python -m research.arena.data        # -> data/master/lab_*.npz / .parquet (never touches the live files)

Stocks: Nifty 500 point-in-time members (research/resmom). Yahoo leaves some splits and demergers
unadjusted. A day whose OPEN already gaps below -38% (or above +60%) of the last close and whose close
stays within 15% of that open is treated as such an event, and earlier prices are rescaled. Real
crashes trade down during the day, so they stay in. Assets: the ETF sleeves, cut at ETF_END.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.resmom import markets
from research.resmom.engine import residual_scores, week_ends
from research.resmom.universe import ROOT

M = ROOT / "data" / "master"
STOCKS, ASSETS, SIG = M / "lab_stocks.parquet", M / "lab_assets.parquet", M / "lab_signals.npz"
ETF_END = "2026-12-17"
LOOK, SKIP = 252, 21


def fix_corporate_actions(close, open_):
    prev = close.ffill().shift(1)
    gap, intra = open_ / prev - 1, close / open_ - 1
    ev = ((gap < -0.38) | (gap > 0.60)) & (intra.abs() < 0.15)
    c, o, log = close.copy(), open_.copy(), []
    for t in ev.columns[ev.any()]:
        for d in ev.index[ev[t]]:
            f = open_.at[d, t] / prev.at[d, t]
            before = c.index < d
            c.loc[before, t] *= f
            o.loc[before, t] *= f
            log.append((t, d, f))
    return c, o, pd.DataFrame(log, columns=["ticker", "date", "factor"])


def signals(close, elig, volume=None):
    """Every stock score, higher = buy. Row t uses data up to the close of t only."""
    c = close.ffill(limit=5)
    lr = np.log(c).diff().clip(-0.4, 0.4)
    base, mkt = residual_scores(close, elig)
    mp = 453
    beta = lr.rolling(756, min_periods=mp).cov(mkt).div(mkt.rolling(756, min_periods=mp).var(), axis=0)
    vol = lr.rolling(126, min_periods=100).std()
    vol12 = lr.rolling(252, min_periods=200).std()
    ma = lambda n: c.rolling(n, min_periods=int(n * .9)).mean()
    ma200, ma50 = ma(200), ma(50)
    r = lambda a, b=0: c.shift(b) / c.shift(a) - 1
    out = {"residual": base, "mom12": r(252, 21), "mom6": r(126, 21), "mom3": r(63), "lowvol": -vol12, "lowbeta": -beta}
    out["sharpe12"] = out["mom12"] / vol12
    ex = lr.sub(0)                                              # residual ratio scores, one beta known on the day
    N = LOOK - SKIP
    X, B, K = ex.to_numpy(np.float32), beta.to_numpy(np.float32), mkt.to_numpy(np.float32)[:, None]
    rs, rd, frog = (np.full(X.shape, np.nan, np.float32) for _ in range(3))
    for t in week_ends(close.index):
        a, b = t - SKIP - N + 1, t - SKIP + 1
        if a < 1:
            continue
        d = X[a:b] - B[t] * K[a:b]
        n = np.isfinite(d).sum(0).astype(np.float32)
        n[n < N * .9] = np.nan
        mean = np.nansum(d, 0) / n
        rs[t] = mean / np.maximum(np.sqrt(np.nansum((d - mean) ** 2, 0) / n), 1e-3)
        rd[t] = mean / np.maximum(np.sqrt(np.nansum(np.minimum(d, 0) ** 2, 0) / n), 1e-3)
        frog[t] = np.nansum(np.sign(X[a:b]), 0) / n            # steady climbs, not jumps
    f = lambda a: pd.DataFrame(a, close.index, close.columns)
    out["res_sharpe"], out["res_sortino"] = f(rs), f(rd)
    out["steady"] = f(frog).where(out["mom12"] > 0)
    out["high52"] = c / c.rolling(252, min_periods=200).max()
    out["reversal1m"] = -r(21)
    out["reversal1w_uptrend"] = (-r(5)).where(c > ma200)
    out["accel"] = r(126) - r(252, 126)
    out["ma_cross"] = (ma50 / ma200 - 1).where(ma50 > ma200)
    out["breakout"] = (r(126) / vol).where(c >= c.rolling(55, min_periods=50).max() * 0.98)
    mom_rank, vol_rank = out["mom12"].rank(axis=1, pct=True), (-vol12).rank(axis=1, pct=True)
    out["mom_lowvol"] = mom_rank + vol_rank
    out["res_lowvol"] = base.rank(axis=1, pct=True) + vol_rank
    out["low_lottery"] = -lr.rolling(21, min_periods=18).max()
    mret = r(21)
    out["season"] = sum(mret.shift(252 * k - 21).fillna(0) for k in (1, 2, 3)).where(mret.shift(252 * 2 - 21).notna())
    if volume is not None:
        tv = (close * volume)
        out["volume_surge"] = (tv.rolling(21, min_periods=15).mean() / tv.rolling(252, min_periods=200).mean()).where(r(63) > 0)
    return out, mkt, vol12


def build_assets():
    """ETF sleeves, with the Nasdaq 100 ETF at fair value: its market price has run up to 25% above the index
    because Indian funds may not add foreign shares freely, and that premium is not a return to count on."""
    import yfinance as yf
    e = pd.read_parquet(M / "etf_sleeves.parquet").loc[:ETF_END]
    keep = [x for x in e["Close"].columns if not x.startswith("^")]
    c, o = e["Close"][keep].copy(), e["Open"][keep].copy()
    y = yf.download(["^NDX", "USDINR=X"], start="2003-12-01", auto_adjust=True, progress=False)["Close"].ffill(limit=5)
    fair = (y["^NDX"] * y["USDINR=X"]).dropna().shift(1)                  # India closes before New York opens
    fair = fair.reindex(c.index, method="ffill", limit=5)
    fair *= .995 ** (np.arange(len(fair)) / 250)
    c["NASDAQ100"], o["NASDAQ100"] = fair * 250 / fair.iloc[-1], np.nan
    pd.concat({"Close": c, "Open": o}, axis=1).to_parquet(ASSETS)


def build():
    raw = pd.read_parquet(markets.NIFTY_PRICES)
    d = markets.load("n500")
    cols = list(d["close"].columns)
    c, o, log = fix_corporate_actions(d["close"], d["open"])
    print(f"{len(log)} unadjusted splits/demergers fixed, {(log.date >= '2007').sum()} since 2007")
    log.to_csv(ROOT / "output" / "arena" / "corporate_actions_fixed.csv", index=False)
    el = d["elig"]
    sig, mkt, vol = signals(c, el, raw["Volume"][cols])
    hist = c.notna().cumsum() >= 453
    ok = el & hist & c.notna()
    we = week_ends(c.index)
    pd.concat({"Close": c, "Open": o}, axis=1).astype("float32").to_parquet(STOCKS)
    idx = pd.DataFrame({"n500": raw["Close"]["^CRSLDX"], "nifty": raw["Close"]["^NSEI"], "ew": np.exp(mkt.fillna(0).cumsum())})
    idx.to_parquet(M / "lab_index.parquet")
    np.savez(SIG, weeks=we, elig=ok.to_numpy()[we], names=np.array(cols), vol=vol.to_numpy(np.float32)[we],
             ind=np.array([str(d["industry"].get(x, x)) for x in cols]),
             **{"s_" + k: v.to_numpy(np.float32)[we] for k, v in sig.items()})
    build_assets()
    print("signals:", len(sig), "weeks", len(we), "stocks", len(cols))


if __name__ == "__main__":
    build()
