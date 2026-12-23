"""
research/sim.py
---------------
Portfolio simulation of a precomputed candidate timeline on any [start, end]
window of rows.  Fractional shares, NAV normalised to 1.0 at the window start.

Options (PortConfig):
  top_n      : names held
  buffer     : hysteresis — a held name is kept while it ranks within
               top_n + buffer (0 = production behaviour: keep only if in top_n)
  weighting  : "drift"  = production rebalance_to (sell exits, split cash
                          equally over NEW names, never resize held ones)
               "equal"  = resize every name to 1/top_n of NAV, skipping
                          trades smaller than `band` x target value
  fees       : cost per side as a fraction of traded value (0.002 = 0.2%)
  fill       : "close"     = fill at the signal day's close (production)
               "next_open" = fill at the next trading day's open
  on_empty   : "hold" = production (no-op when nothing passes)
               "cash" = sell everything when nothing passes
  regime     : optional boolean array (T,) — False on a signal day => target
               is empty (go to cash, or hold if on_empty == "hold")
  capital    : starting cash in currency units (0 = normalised 1.0, fractional)
  whole_shares: buy integer share counts only; a new name whose single share
               does not fit its cash slot is skipped for the next candidate
  fee_fixed  : flat cost per order in currency units (needs capital > 0)
  cash_rate  : annual interest on idle cash (e.g. a liquid ETF); 0 = none
Prices are yfinance auto-adjusted, so historical share prices are understated
after splits/bonuses: the whole-share affordability check is optimistic in
early years.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np


@dataclass(frozen=True)
class PortConfig:
    top_n: int = 10
    buffer: int = 0
    weighting: str = "drift"
    band: float = 0.25
    fees: float = 0.002
    fill: str = "next_open"
    on_empty: str = "cash"
    capital: float = 0.0
    whole_shares: bool = False
    fee_fixed: float = 0.0
    cash_rate: float = 0.0

    def key(self) -> str:
        return "|".join(f"{k}={v}" for k, v in asdict(self).items())


def _metrics(nav: np.ndarray, dates, rfr: float) -> Dict[str, float]:
    n_years = (dates[-1] - dates[0]).days / 365.25
    total = nav[-1] / nav[0]
    cagr = total ** (1 / max(n_years, 1e-6)) - 1
    dd = (nav / np.maximum.accumulate(nav) - 1).min()
    r = np.diff(nav) / nav[:-1]
    vol = r.std(ddof=1) * np.sqrt(252) if len(r) > 2 else np.nan
    drfr = (1 + rfr) ** (1 / 252) - 1
    sharpe = (r.mean() - drfr) * 252 / vol if vol and vol > 0 else np.nan
    return {"cagr": cagr, "max_dd": dd, "sharpe": sharpe, "vol": vol,
            "calmar": cagr / abs(dd) if dd < 0 else np.nan, "n_years": n_years}


def simulate(panels, timeline: Dict[int, np.ndarray], start: int, end: int,
             pc: PortConfig, regime: Optional[np.ndarray] = None,
             rfr: float = 0.065, return_nav: bool = False) -> Dict:
    """
    Run the strategy on rows [start, end] inclusive. A signal on row R is
    used if start <= R and its fill row (R or R+1) <= end.
    """
    C, O, Cff = panels.C, panels.O, panels.Cff
    N = C.shape[1]
    lag = 1 if pc.fill == "next_open" else 0
    events = sorted(R for R in timeline if start <= R and R + lag <= end)

    cash = pc.capital if pc.capital > 0 else 1.0
    ffix = pc.fee_fixed if pc.capital > 0 else 0.0
    whole = pc.whole_shares and pc.capital > 0
    fees_paid = 0.0
    sh = np.zeros(N)
    nav = np.empty(end - start + 1)
    traded = 0.0
    n_trades = 0
    pos_days = 0.0
    cash_days = 0
    last = start
    fee = pc.fees
    dcash = (1 + pc.cash_rate) ** (1 / 252) - 1

    def mark(upto):  # fill nav for rows [last, upto)
        nonlocal last, pos_days, cash_days, cash
        if upto <= last:
            return
        held = np.flatnonzero(sh)
        if len(held):
            v = Cff[last:upto][:, held] @ sh[held]
        else:
            v = np.zeros(upto - last)
        if dcash and cash > 0:
            g = (1 + dcash) ** np.arange(1, upto - last + 1)
            nav[last - start:upto - start] = cash * g + v
            cash *= g[-1]
        else:
            nav[last - start:upto - start] = cash + v
        pos_days += len(held) * (upto - last)
        if len(held) == 0:
            cash_days += upto - last
        last = upto

    for R in events:
        f = R + lag
        mark(f)  # rows before the fill day use old holdings
        ordered = timeline[R]
        if regime is not None and not regime[R]:
            ordered = ordered[:0]
        if pc.fill == "next_open":
            px = O[f].copy()
            bad = ~np.isfinite(px) | (px <= 0)
            px[bad] = Cff[f][bad] if f > 0 else np.nan
        else:
            px = Cff[f].copy()

        held = set(np.flatnonzero(sh).tolist())
        if len(ordered) == 0:
            if pc.on_empty == "hold":
                continue
            target = []
        else:
            cand = [int(i) for i in ordered if np.isfinite(px[i]) and px[i] > 0]
            keep = [i for i in cand[: pc.top_n + pc.buffer] if i in held][: pc.top_n]
            target = keep + [i for i in cand if i not in keep][: pc.top_n - len(keep)]
        tset = set(target)
        if not whole:
            pass
        elif target and pc.weighting == "drift":
            # cash available after selling the exits decides which new names fit
            free = cash + sum(sh[i] * (px[i] if np.isfinite(px[i]) else Cff[f - 1, i]) * (1 - fee) - ffix
                              for i in held - set(keep))
            slots = pc.top_n - len(keep)
            per = free / slots if slots else 0.0
            new = [i for i in cand if i not in keep and px[i] * (1 + fee) + ffix <= per][:slots]
            target = keep + new
            tset = set(target)

        # sells of names leaving the portfolio
        for i in held - tset:
            p = px[i] if np.isfinite(px[i]) else Cff[f - 1, i]
            val = sh[i] * p
            cash += val * (1 - fee) - ffix; traded += val; n_trades += 1
            fees_paid += val * fee + ffix
            sh[i] = 0.0

        if target:
            if pc.weighting == "drift":
                new = [i for i in target if i not in held]
                if new and cash > 0:
                    per = cash / len(new)
                    for i in new:
                        q = (per - ffix) / (1 + fee) / px[i]
                        if whole:
                            q = np.floor(q)
                        if q <= 0:
                            continue
                        cost = q * px[i]
                        sh[i] = q
                        cash -= cost * (1 + fee) + ffix
                        fees_paid += cost * fee + ffix
                        traded += cost; n_trades += 1
                    cash = max(cash, 0.0) if not whole else cash
            else:  # equal weight with tolerance band
                navf = cash + sum(sh[i] * px[i] for i in tset if sh[i])
                tv = navf / pc.top_n * (1 - fee)
                buys = []
                for i in target:
                    cur = sh[i] * px[i]
                    diff = tv - cur
                    if cur > 0 and abs(diff) < pc.band * tv:
                        continue
                    if diff < 0:
                        q = -diff / px[i]
                        if whole:
                            q = np.floor(q)
                        if q <= 0:
                            continue
                        sh[i] -= q
                        cash += q * px[i] * (1 - fee) - ffix; traded += q * px[i]; n_trades += 1
                        fees_paid += q * px[i] * fee + ffix
                    elif diff > 0:
                        buys.append((i, diff))
                need = sum(d for _, d in buys) * (1 + fee) + ffix * len(buys)
                scale = min(1.0, cash / need) if need > 0 else 0.0
                for i, d in buys:
                    d = d * scale - ffix * (1 if scale < 1 else 0)
                    q = d / px[i]
                    if whole:
                        q = np.floor(q)
                    if q <= 0:
                        continue
                    sh[i] += q
                    cash -= q * px[i] * (1 + fee) + ffix; traded += q * px[i]; n_trades += 1
                    fees_paid += q * px[i] * fee + ffix
                cash = max(cash, 0.0) if not whole else cash
    mark(end + 1)

    dates = panels.index[start:end + 1]
    out = _metrics(nav, dates, rfr)
    yrs = max(out["n_years"], 1e-6)
    out["turnover"] = traded / nav.mean() / yrs          # one-way traded value / NAV / yr
    out["trades_per_year"] = n_trades / yrs
    out["avg_positions"] = pos_days / len(nav)
    out["pct_cash_days"] = cash_days / len(nav)
    out["fees_per_year_pct"] = fees_paid / nav.mean() / yrs
    out["end_value"] = nav[-1]
    if return_nav:
        out["nav"] = nav
    return out


def ew_buy_hold(panels, start: int, end: int, fee: float = 0.002, rfr: float = 0.065,
                return_nav: bool = False) -> Dict:
    """Equal-weight buy-and-hold of every (eligible) name priced on the start row."""
    C, Cff = panels.C, panels.Cff
    ok = np.isfinite(C[start]) & (C[start] > 0)
    if panels.elig is not None:
        ok &= panels.elig[start]
    idx = np.flatnonzero(ok)
    sh = (1 - fee) / len(idx) / C[start, idx]
    nav = Cff[start:end + 1][:, idx] @ sh
    nav = np.where(np.isfinite(nav), nav, np.nan)
    nav = np.concatenate([[1.0], nav[1:]])
    out = _metrics(nav, panels.index[start:end + 1], rfr)
    if return_nav:
        out["nav"] = nav
    return out


def index_buy_hold(panels, start: int, end: int, rfr: float = 0.065) -> Dict:
    if panels.bench is None:
        return {}
    b = panels.bench.to_numpy()[start:end + 1]
    return _metrics(b / b[0], panels.index[start:end + 1], rfr)
