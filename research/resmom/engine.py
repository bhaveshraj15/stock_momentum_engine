"""Residual momentum, built from scratch: signal + small-account backtester.

Signal (Blitz, Huij & Martens 2011, daily-data version)
  r_i, r_m  daily log returns of stock i and of the market (equal-weight average of the
            index members that day, so it matches the universe being traded)
  beta_i    rolling `beta_days` OLS slope of r_i on r_m (all data up to t)
  resid     sum over days t-look..t-skip of (r_i - beta_i * r_m)
  score     resid / (residual volatility * sqrt(window))      (a t-statistic)

Portfolio (checked every week, traded at the month turn)
  - candidates: index members on that day with >= beta_days*0.6 of history, finite score,
    and one share affordable within one slot (small account)
  - month turn: hold the top `top_n` by score; a holding is kept while rank <= `buffer`.
    It happens only when the month's last trading day also ends the trading week (about 5
    times a year): this is the rule all reported results used
  - other weeks: sell a holding only if it left the index or rank > `exit_rank`, and
    fill any empty slot (after a sale, or when the market filter turns back on)
  - optional market filter: if the market index is below its `sma`-day average on the
    check day, sell everything and wait in cash
  - optional `max_per_industry` (industry from the NSE list the stock last appeared in)
  - new buys get equal shares of the cash; holdings are not resized (fewer trades)

Execution: decide on the last trading day of the week (Friday close), fill at the next
open (Monday). Whole shares, fees pct per side + fixed per order, idle cash earns
`cash_rate`. A held stock with no price for DEAD_DAYS trading days in a row (delisted / merged) is sold at
its last close.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- signal
def _market_fit(close, elig, beta_days):
    """Clipped daily log returns, market return, beta and residual variance (all data up to each day)."""
    lr = np.log(close).diff()
    lr = lr.where(np.isfinite(lr))
    lr = lr.clip(-0.4, 0.4)
    mkt = lr.where(elig).mean(axis=1)                      # equal-weight market of members
    mp = int(beta_days * 0.6)
    cov = lr.rolling(beta_days, min_periods=mp).cov(mkt)
    var_m = mkt.rolling(beta_days, min_periods=mp).var()
    beta = cov.div(var_m, axis=0)
    var_i = lr.rolling(beta_days, min_periods=mp).var()
    return lr, mkt, beta, (var_i - beta.pow(2).mul(var_m, axis=0)).clip(lower=1e-10)


def residual_scores(close: pd.DataFrame, elig: pd.DataFrame, beta_days=756, look=252, skip=21):
    lr, mkt, beta, resvar = _market_fit(close, elig, beta_days)
    n = look - skip
    sr = lr.rolling(n, min_periods=int(n * 0.9)).sum().shift(skip)
    sm = mkt.rolling(n, min_periods=int(n * 0.9)).sum().shift(skip)
    resid = sr - beta.mul(sm, axis=0)
    return resid / (np.sqrt(resvar) * np.sqrt(n)), mkt


def sortino_scores(close: pd.DataFrame, elig: pd.DataFrame, beta_days=756, look=252, skip=21, cash_rate=0.06):
    """The residual score with Sortino ratios in place of returns:
    (stock's Sortino - beta * market's Sortino) / residual volatility, over days t-look..t-skip.
    Sortino = mean daily return above cash / downside deviation (all days, gains count as 0), annualised."""
    lr, mkt, beta, resvar = _market_fit(close, elig, beta_days)
    n = look - skip

    def sortino(r):
        x = r - cash_rate / 252
        roll = lambda v: v.rolling(n, min_periods=int(n * 0.9)).mean()
        down = np.sqrt(roll(x.clip(upper=0) ** 2).clip(lower=0)).clip(lower=1e-3)    # floor: stale prices
        return (roll(x) / down).shift(skip) * np.sqrt(252)
    return (sortino(lr) - beta.mul(sortino(mkt), axis=0)) / np.sqrt(resvar)


def plain_scores(close: pd.DataFrame, look=252, skip=21):
    """Plain 12-1 momentum (for comparison)."""
    return close.shift(skip) / close.shift(look) - 1


DEAD_DAYS = 5


# --------------------------------------------------------------------------- config
@dataclass
class Config:
    top_n: int = 10
    buffer: int = 20                # keep a holding at the month turn while rank <= buffer
    exit_rank: int = 40             # weekly: sell earlier if rank falls below this
    sma: int = 0                    # market filter (0 = off), days of SMA on the market index
    max_per_industry: int = 0       # 0 = no cap
    signal: str = "residual"        # residual | plain | sortino (chooses markets.py score_<signal>)
    beta_days: int = 756
    look: int = 252
    skip: int = 21
    capital: float = 50_000.0
    pct: float = 0.0017             # STT + charges + slippage, per side
    fixed: float = 10.0             # per order
    cash_rate: float = 0.06
    price_buffer: float = 0.01      # size buys as if the open is 1% above the close
    whole: bool = True              # whole shares (False = fractional, e.g. Trade Republic)


@dataclass
class Result:
    nav: pd.Series
    trades: pd.DataFrame
    invested: pd.Series
    holdings: dict = field(default_factory=dict)
    cash: float = 0.0
    pending: tuple = ((), ())          # (sell tickers, buy tickers) decided at the last row, not yet filled


def week_ends(idx: pd.DatetimeIndex) -> np.ndarray:
    s = pd.Series(np.arange(len(idx)), index=idx)
    k = idx.isocalendar()
    return s.groupby([k.year.values, k.week.values]).max().sort_values().to_numpy()


def month_ends(idx: pd.DatetimeIndex, last_is_month_end: bool | None = None) -> set:
    """Rows that are the last trading day of their month. The newest row only counts if the month
    is really over: the next weekday is in another month, or `last_is_month_end` says so (for a
    month whose remaining weekdays are all exchange holidays, which prices alone cannot show)."""
    s = pd.Series(np.arange(len(idx)), index=idx)
    out = set(s.groupby(idx.to_period("M")).max().to_numpy())
    if last_is_month_end is None:
        last_is_month_end = (idx[-1] + pd.offsets.BDay(1)).month != idx[-1].month
    if not last_is_month_end:
        out.discard(len(idx) - 1)
    return out


# --------------------------------------------------------------------------- backtest
def backtest(close: pd.DataFrame, open_: pd.DataFrame, elig: pd.DataFrame, cfg: Config,
             start="2006-01-01", end=None, score: pd.DataFrame | None = None,
             mkt_index: pd.Series | None = None, industry: dict | None = None,
             first_trade_now: bool = False, last_is_month_end: bool | None = None) -> Result:
    idx = close.index
    cols = list(close.columns)
    if score is None:
        a = (cfg.beta_days, cfg.look, cfg.skip)
        score = (residual_scores(close, elig, *a)[0] if cfg.signal == "residual"
                 else sortino_scores(close, elig, *a, cfg.cash_rate) if cfg.signal == "sortino"
                 else plain_scores(close, cfg.look, cfg.skip))
    S = score.to_numpy(float)
    E = elig.to_numpy(bool)
    C = close.to_numpy(float)
    Cff = close.ffill().to_numpy(float)
    O = open_.to_numpy(float)
    # row of each stock's latest price as of every day (causal); a holding with no price for
    # DEAD_DAYS rows in a row counts as delisted/merged and is sold at its last close
    rows = np.arange(len(idx), dtype=float)[:, None]
    last_pos = pd.DataFrame(np.where(close.notna().to_numpy(), rows, np.nan)).ffill().to_numpy()
    hist = close.notna().cumsum().to_numpy()
    bull = np.ones(len(idx), bool)
    if cfg.sma and mkt_index is not None:
        m = mkt_index.reindex(idx).ffill()
        bull = (m > m.rolling(cfg.sma).mean()).fillna(True).to_numpy()
    ind = [(industry or {}).get(c, c) for c in cols]

    s = int(idx.searchsorted(pd.Timestamp(start)))
    e = len(idx) - 1 if end is None else int(idx.searchsorted(pd.Timestamp(end), side="right")) - 1
    weeks = [w for w in week_ends(idx) if s <= w <= e]
    months = month_ends(idx, last_is_month_end)
    if first_trade_now:
        months = months | {weeks[0]} if weeks else months
    dcash = (1 + cfg.cash_rate) ** (1 / 252) - 1

    cash, sh = cfg.capital, np.zeros(len(cols))
    nav = np.full(e - s + 1, np.nan)
    inv = np.zeros(e - s + 1)
    trades = []
    pending = None                           # (sells, buys) decided at a week end, filled next open
    wset = set(weeks)

    for r in range(s, e + 1):
        # 1) fills at today's open
        if pending is not None:
            sells, buys = pending
            pending = None
            for i in sells:
                p = O[r, i] if np.isfinite(O[r, i]) else Cff[r - 1, i]
                v = sh[i] * p
                cash += v * (1 - cfg.pct) - cfg.fixed
                trades.append((idx[r], cols[i], -sh[i], p, -v))
                sh[i] = 0
            if buys:
                budget = cash / len(buys)
                for i in buys:
                    p = O[r, i]
                    if not np.isfinite(p):
                        continue
                    q = (budget - cfg.fixed) / (1 + cfg.pct) / p
                    q = np.floor(q) if cfg.whole else q
                    if q <= 0:
                        continue
                    v = q * p
                    cash -= v * (1 + cfg.pct) + cfg.fixed
                    sh[i] += q
                    trades.append((idx[r], cols[i], q, p, v))
        # 2) delisted / merged holdings: sell at the last close
        for i in np.flatnonzero(sh):
            if np.isfinite(last_pos[r, i]) and r - last_pos[r, i] >= DEAD_DAYS:
                p = Cff[r, i]
                v = sh[i] * p
                cash += v * (1 - cfg.pct) - cfg.fixed
                trades.append((idx[r], cols[i], -sh[i], p, -v))
                sh[i] = 0
        # 3) mark to market
        cash *= 1 + dcash
        held = np.flatnonzero(sh)
        hv = float(np.nansum(sh[held] * Cff[r, held]))
        v = cash + hv
        nav[r - s] = v
        inv[r - s] = hv / v if v > 0 else 0
        # 4) weekly decision
        if r in wset:
            sc = S[r]
            ok = E[r] & np.isfinite(sc) & (hist[r] >= int(cfg.beta_days * 0.6)) & np.isfinite(C[r])
            order = np.flatnonzero(ok)[np.argsort(-sc[ok])]
            rank = {i: k + 1 for k, i in enumerate(order)}
            held = set(np.flatnonzero(sh).tolist())
            if not bull[r]:
                pending = (sorted(held), []) if held else None
                continue
            month_turn = r in months
            lim = cfg.buffer if month_turn else cfg.exit_rank
            keep = [i for i in held if E[r, i] and rank.get(i, 10 ** 9) <= lim]
            sells = sorted(held - set(keep))
            slots = cfg.top_n - len(keep)
            if not month_turn and not sells and slots <= 0:
                continue                                         # nothing to do this week
            # never let a mid-month refill buy more than the slots that were freed
            buys = []
            if slots > 0:
                free_cash = cash + sum(sh[i] * Cff[r, i] * (1 - cfg.pct) - cfg.fixed for i in sells)
                per = free_cash / slots
                cnt = {}
                for i in keep:
                    cnt[ind[i]] = cnt.get(ind[i], 0) + 1
                for i in order:
                    if len(buys) >= slots:
                        break
                    if i in keep:
                        continue
                    if cfg.whole and C[r, i] * (1 + cfg.price_buffer) * (1 + cfg.pct) + cfg.fixed > per:
                        continue                                 # one share costs more than a slot
                    if cfg.max_per_industry and cnt.get(ind[i], 0) >= cfg.max_per_industry:
                        continue
                    buys.append(i)
                    cnt[ind[i]] = cnt.get(ind[i], 0) + 1
            if sells or buys:
                pending = (sells, buys)

    nav = pd.Series(nav, index=idx[s:e + 1])
    tr = pd.DataFrame(trades, columns=["date", "asset", "qty", "price", "value"])
    hold = {cols[i]: sh[i] for i in np.flatnonzero(sh)}
    pend = ((), ()) if pending is None else (tuple(cols[i] for i in pending[0]), tuple(cols[i] for i in pending[1]))
    return Result(nav, tr, pd.Series(inv, index=idx[s:e + 1]), hold, cash, pend)


# --------------------------------------------------------------------------- metrics
def metrics(nav: pd.Series, trades: pd.DataFrame | None = None, invested: pd.Series | None = None) -> dict:
    nav = nav.dropna()
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1 if yrs > 0 else np.nan
    dd = (nav / nav.cummax() - 1).min()
    r = nav.pct_change().dropna()
    sharpe = (r.mean() * 252 - 0.06) / (r.std() * np.sqrt(252)) if r.std() > 0 else np.nan
    yr = nav.resample("YE").last()
    yr = pd.concat([nav.iloc[:1], yr]).pct_change().dropna()
    # robust: rolling 3-year windows of CAGR - 0.5*|maxDD|, 0.5*median + 0.5*p25
    w = []
    for a in pd.date_range(nav.index[0], nav.index[-1] - pd.DateOffset(years=3), freq="6MS"):
        p = nav[(nav.index >= a) & (nav.index < a + pd.DateOffset(years=3))]
        if len(p) > 500:
            c = (p.iloc[-1] / p.iloc[0]) ** (1 / 3) - 1
            w.append(c - 0.5 * abs((p / p.cummax() - 1).min()))
    robust = 0.5 * np.median(w) + 0.5 * np.percentile(w, 25) if w else np.nan
    out = dict(cagr=cagr, maxdd=dd, sharpe=sharpe, worst_year=yr.min(), robust=robust)
    if trades is not None:
        t = trades[(trades.date >= nav.index[0]) & (trades.date <= nav.index[-1])]
        out["trades_yr"] = len(t) / yrs if yrs > 0 else np.nan
    if invested is not None:
        out["invested"] = invested.loc[nav.index[0]:nav.index[-1]].mean()
    return out
