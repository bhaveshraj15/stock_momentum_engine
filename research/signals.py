"""
research/signals.py
-------------------
Vectorised re-implementation of the Scorer pipeline used by the backtest:

    gates   : TrendFilter (Close >= EMA_fast >= EMA_slow), MinReturnFilter
              (252-day return >= hurdle), optional VolumeConfirm
    scorers : MomentumFilter (sum of per-period ranks) + VolumeScore, each
              percentile-ranked among gate passers and blended by weight
    post    : greedy DiversificationFilter on 126-day log-return correlation

Indicator panels are computed ONCE over the full history (T x N arrays), so a
signal on date R is a row lookup instead of re-running per-ticker pandas loops
on a fresh slice (the production engine re-slices for every rebalance).

Differences from the production code, all switchable:
  * EMA seed: production seeds each EMA at the first row of the slice it is
    given (start - lookback - 60d); here EMAs run over the whole history.
    After ~3x span the difference is negligible (see check_equivalence.py).
  * require_all_lookbacks=True fixes review finding C1 (a ticker missing a
    long lookback got a *better* rank sum).  False = legacy behaviour.
  * mode="sortino" uses true downside deviation sqrt(mean(min(r,0)^2))
    (finding C2); mode="sortino_legacy" reproduces the old std-of-negatives.
  * skip_days: momentum window ends skip_days before R (12-1 style, C4).
  * vol_adjust: optional scorer = 6m return / 6m daily vol (risk-adjusted).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SignalConfig:
    lookbacks: Tuple[int, ...] = (3, 6, 9, 12)
    mode: str = "returns"              # returns | sharpe | sortino | sortino_legacy
    skip_days: int = 0
    use_trend_gate: bool = True
    ema_fast: int = 50
    ema_slow: int = 100
    use_minret_gate: bool = True
    min_return: float = 0.065          # hurdle; production uses universe rfr
    volume_confirm: bool = False
    volume_weight: float = 0.3         # 0 => momentum only
    require_all_lookbacks: bool = True
    diversify: bool = True
    div_threshold: float = 0.85
    div_window: int = 126
    rebalance: str = "weekly"          # weekly | monthly | biweekly

    def key(self) -> str:
        d = asdict(self)
        return "|".join(f"{k}={v}" for k, v in d.items())


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

class Panels:
    """Full-history arrays for one universe. Built once per process."""

    def __init__(self, raw: pd.DataFrame, benchmark: Optional[str] = None,
                 eligibility: Optional[pd.DataFrame] = None, rfr: float = 0.065):
        self.rfr = rfr
        tickers = [t for t in raw["Close"].columns if t != benchmark]
        self.tickers: List[str] = tickers
        self.index: pd.DatetimeIndex = raw.index
        close = raw["Close"][tickers].astype(float)
        self.close_df = close
        self.C = close.to_numpy()
        self.O = raw["Open"][tickers].astype(float).to_numpy()
        self.V = raw["Volume"][tickers].astype(float).to_numpy()
        self.Cff = close.ffill().to_numpy()            # for valuation
        valid = ~np.isnan(self.C)
        self.cnt = np.cumsum(valid, axis=0)            # rows of history so far
        self.bench = (raw["Close"][benchmark].astype(float).ffill()
                      if benchmark and benchmark in raw["Close"].columns else None)
        # point-in-time membership (True = index member that day). None = all.
        if eligibility is not None:
            el = eligibility.reindex(index=self.index, columns=tickers).ffill()
            self.elig = el.fillna(False).to_numpy(dtype=bool)
        else:
            self.elig = None
        self._cache: Dict[tuple, np.ndarray] = {}
        self.logret = np.log(close / close.shift(1)).to_numpy()

    # -- cached building blocks ------------------------------------------------
    def _c(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def ema(self, span: int) -> np.ndarray:
        return self._c(("ema", span),
                       lambda: self.close_df.ewm(span=span, adjust=False).mean().to_numpy())

    def ret(self, lag_end: int, length: int) -> np.ndarray:
        """C[t-lag_end] / C[t-lag_end-length] - 1  (row positions)."""
        def f():
            c = self.close_df
            return (c.shift(lag_end) / c.shift(lag_end + length) - 1).to_numpy()
        return self._c(("ret", lag_end, length), f)

    def daily_ret(self) -> pd.DataFrame:
        return self._c(("dret",), lambda: self.close_df.pct_change(fill_method=None))

    def roll(self, kind: str, length: int, lag: int) -> np.ndarray:
        def f():
            r = self.daily_ret()
            if kind == "sum":
                x = r.rolling(length).sum()
            elif kind == "std":
                x = r.rolling(length).std()
            elif kind == "dd":   # downside deviation
                x = np.sqrt((r.clip(upper=0) ** 2).rolling(length).mean())
            elif kind == "negstd":  # legacy: std of negative days only
                x = r.where(r < 0).rolling(length, min_periods=2).std()
            else:
                raise ValueError(kind)
            return x.shift(lag).to_numpy()
        return self._c(("roll", kind, length, lag), f)

    def vol_mean(self, n: int) -> np.ndarray:
        return self._c(("vm", n), lambda: pd.DataFrame(self.V).rolling(n).mean().to_numpy())


# ---------------------------------------------------------------------------
# Rebalance dates
# ---------------------------------------------------------------------------

def rebalance_positions(index: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """Row positions of the first trading day of each period (whole history)."""
    if freq == "weekly":
        per = index.to_period("W-SUN")
    elif freq == "biweekly":
        w = index.to_period("W-SUN")
        per = pd.Index([p.ordinal // 2 for p in w])
    elif freq == "monthly":
        per = index.to_period("M")
    elif freq == "quarterly":
        per = index.to_period("Q")
    else:
        raise ValueError(freq)
    per = np.asarray(per)
    first = np.ones(len(index), dtype=bool)
    first[1:] = per[1:] != per[:-1]
    return np.flatnonzero(first)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _rank_desc_min(x: np.ndarray) -> np.ndarray:
    """pandas rank(ascending=False, method='min', na_option='keep')."""
    return pd.Series(x).rank(ascending=False, method="min").to_numpy()


def _pct_rank(x: np.ndarray) -> np.ndarray:
    """pandas rank(ascending=True, pct=True) — average ties, NaN kept."""
    return pd.Series(x).rank(ascending=True, pct=True).to_numpy()


class SignalEngine:
    """Produces, for every rebalance row, the ordered list of candidate tickers."""

    def __init__(self, panels: Panels, cfg: SignalConfig):
        self.p = panels
        self.cfg = cfg
        self._prep()

    def _prep(self):
        p, c = self.p, self.cfg
        T, N = p.C.shape
        gate = ~np.isnan(p.C)
        if c.use_trend_gate:
            ef, es = p.ema(c.ema_fast), p.ema(c.ema_slow)
            gate &= (p.C >= ef) & (ef >= es) & (p.cnt >= c.ema_slow)
        if c.use_minret_gate:
            r252 = p.ret(0, 252)
            gate &= (r252 >= c.min_return) & (p.cnt > 252)
        if c.volume_confirm or c.volume_weight > 0:
            v21, v63, v252 = p.vol_mean(21), p.vol_mean(63), p.vol_mean(252)
        if c.volume_confirm:
            with np.errstate(invalid="ignore"):
                gate &= (v21 > v63) & (v63 > v252) & (p.cnt >= 252)
        if p.elig is not None:
            gate &= p.elig
        self.gate = gate

        # per-period raw momentum scores (T x N each)
        mats = []
        for m in c.lookbacks:
            L = 21 * m
            s = c.skip_days
            if c.mode == "returns":
                x = p.ret(s, L)
            elif c.mode == "sharpe":
                x = (p.roll("sum", L, s) - p.rfr * m / 12) / (p.roll("std", L, s) * np.sqrt(L))
            elif c.mode == "sortino":
                x = (p.roll("sum", L, s) - p.rfr * m / 12) / (p.roll("dd", L, s) * np.sqrt(L))
            elif c.mode == "sortino_legacy":
                x = (p.roll("sum", L, s) - p.rfr * m / 12) / (p.roll("negstd", L, s) * np.sqrt(L))
            elif c.mode == "voladj":
                x = p.ret(s, L) / (p.roll("std", L, s) * np.sqrt(252))
            else:
                raise ValueError(c.mode)
            x = np.where(p.cnt >= L + 1 + s, x, np.nan)
            x = np.where(np.isfinite(x), x, np.nan)
            mats.append(x)
        self.mom = np.stack(mats, axis=2)   # T x N x P

        if c.volume_weight > 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                vs = (v21 / v252) * np.sqrt(np.clip(v63 / v252, 0, None))
            vs = np.where((p.cnt >= 252) & np.isfinite(vs), np.round(vs, 4), np.nan)
            self.vscore = vs
        else:
            self.vscore = None

    def ranked(self, t: int, rfr_unused: float = 0.0) -> np.ndarray:
        """Ordered (best first) ticker indices passing gates at row t (pre-diversification)."""
        c = self.cfg
        idx = np.flatnonzero(self.gate[t])
        if len(idx) == 0:
            return idx
        mom = self.mom[t, idx, :]
        ranks = np.column_stack([_rank_desc_min(mom[:, j]) for j in range(mom.shape[1])])
        if c.require_all_lookbacks:
            rs = np.where(np.isnan(ranks).any(axis=1), np.nan, ranks.sum(axis=1))
        else:
            allnan = np.isnan(ranks).all(axis=1)
            rs = np.where(allnan, np.nan, np.nansum(ranks, axis=1))
        mom_score = _pct_rank(-rs)
        if self.vscore is not None:
            vol_score = _pct_rank(self.vscore[t, idx])
            w_m, w_v = 1.0 - c.volume_weight, c.volume_weight
            num = np.nan_to_num(mom_score) * w_m + np.nan_to_num(vol_score) * w_v
            den = (~np.isnan(mom_score)) * w_m + (~np.isnan(vol_score)) * w_v
            with np.errstate(invalid="ignore", divide="ignore"):
                final = np.where(den > 0, num / den, np.nan)
        else:
            final = mom_score
        ok = ~np.isnan(final)
        idx, final = idx[ok], final[ok]
        rank = pd.Series(final).rank(ascending=False, method="min").to_numpy()
        order = np.argsort(rank, kind="mergesort")
        return idx[order]

    def diversified(self, t: int, ordered: np.ndarray, limit: Optional[int] = None) -> np.ndarray:
        c = self.cfg
        if not c.diversify or len(ordered) <= 1:
            return ordered if limit is None else ordered[:limit]
        w = c.div_window
        lo = max(0, t - w + 1)
        R = self.p.logret[lo + 1:t + 1]          # returns of last `w` closes
        acc: List[int] = []
        for i in ordered:
            if not acc:
                acc.append(i); continue
            cols = [i] + acc
            sub = R[:, cols]
            if np.isnan(sub).any():
                corr = pd.DataFrame(sub).corr().to_numpy()[0, 1:]
            else:
                corr = np.corrcoef(sub, rowvar=False)[0, 1:]
            mc = np.nanmax(np.abs(corr)) if np.isfinite(corr).any() else np.nan
            if not (mc > c.div_threshold):
                acc.append(i)
            if limit is not None and len(acc) >= limit:
                break
        return np.array(acc, dtype=int)

    def timeline(self, start_row: int = 0, max_len: int = 40) -> Dict[int, np.ndarray]:
        """{rebalance row: ordered candidate indices (diversified, capped at max_len)}."""
        out = {}
        for t in rebalance_positions(self.p.index, self.cfg.rebalance):
            if t < start_row:
                continue
            out[int(t)] = self.diversified(t, self.ranked(t), limit=max_len)
        return out

    def breadth(self) -> np.ndarray:
        """Fraction of available tickers passing the gate each day."""
        avail = ~np.isnan(self.p.C)
        if self.p.elig is not None:
            avail &= self.p.elig
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.gate.sum(1) / np.maximum(avail.sum(1), 1)
