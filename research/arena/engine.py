"""One real-size account (Rs 50,000, whole shares) that can hold stocks and asset-class ETFs together.

Decide at the week's last close, fill at the next open. Costs 0.17% + Rs 10 per order (ETFs 0.10%),
idle cash earns 6%. Optional tax, lot by lot (FIFO), paid at the end of March: shares and Indian equity
ETFs 20% short term / 12.5% long term above Rs 1.25 lakh a year; gold, silver and foreign ETFs SLAB
short term / 12.5% long term; interest SLAB. Losses are set off and carried forward.
A stock without a price for 5 days is sold at its last close.
"""
from __future__ import annotations

import functools
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from research.arena import data as D

CAPITAL, FIXED, PCT_STOCK, PCT_ETF, CASH, SLAB = 50_000.0, 10.0, 0.0017, 0.0010, 0.06, 0.30
NON_EQUITY = {"GOLD", "SILVER", "NASDAQ100", "SP500", "HANGSENG"}
DEV = ("2007-01-01", "2020-12-31")
LATER = ("2021-01-01", None)


class Panel:
    """Prices and signals as arrays. `cut` drops everything after a date (used by the look-ahead test)."""

    def __init__(self, stocks, assets, sig, index):
        s, a = stocks.loc[:D.ETF_END], assets
        self.idx = s.index
        self.stock_names, self.asset_names = list(s["Close"].columns), list(a["Close"].columns)
        self.ns, self.na = len(self.stock_names), len(self.asset_names)
        self.names = self.stock_names + self.asset_names
        ac, ao = a["Close"].reindex(self.idx), a["Open"].reindex(self.idx)
        C = np.hstack([s["Close"].to_numpy(np.float64), ac.to_numpy(np.float64)])
        self.O = np.hstack([s["Open"].to_numpy(np.float64), ao.to_numpy(np.float64)])
        rows = np.where(np.isfinite(C), np.arange(len(C))[:, None], -1)
        self.last = np.maximum.accumulate(rows, axis=0)
        self.C = np.where(self.last >= 0, C[np.maximum(self.last, 0), np.arange(C.shape[1])], np.nan)
        w = sig["weeks"]
        k = w < len(self.idx)
        self.weeks, self.elig = w[k], sig["elig"][k]
        self.sig = {n[2:]: sig[n][k] for n in sig if n.startswith("s_")}
        self.ind = sig["ind"]
        self.vol = sig["vol"][k]
        self.index = index.reindex(self.idx).ffill()
        self.month_turn = np.zeros(len(self.weeks), bool)
        last = pd.Series(np.arange(len(self.idx)), self.idx).groupby(self.idx.to_period("M")).max().to_numpy()
        self.month_turn = np.isin(self.weeks, last)
        self.A = self.C[:, self.ns:]
        self.pct = np.r_[np.full(self.ns, PCT_STOCK), np.full(self.na, PCT_ETF)]
        self.noneq = np.array([n in NON_EQUITY for n in self.names])
        fy = self.idx.year + (self.idx.month >= 4)
        self.fy_end = np.r_[fy[1:] != fy[:-1], False]

    def asset(self, name):
        return self.ns + self.asset_names.index(name)

    @functools.lru_cache(None)
    def bull(self, sma, which="n500"):
        m = self.index[which]
        b = np.ones(len(self.idx), bool) if not sma else (m > m.rolling(sma).mean()).to_numpy() | m.rolling(sma).mean().isna().to_numpy()
        return b[self.weeks]


_P = None


def panel():
    global _P
    if _P is None:
        z = np.load(D.SIG, allow_pickle=False)
        _P = Panel(pd.read_parquet(D.STOCKS), pd.read_parquet(D.ASSETS), {k: z[k] for k in z.files},
                   pd.read_parquet(D.M / "lab_index.parquet"))
    return _P


# ----------------------------------------------------------------------------- books
class StockBook:
    """Top names by a score. Full review every 4 weeks (or 'monthturn'), weekly exits only for bad ranks."""

    def __init__(self, score, top_n=15, buffer=2.0, exit_mult=4, sma=100, cap=3, sched=0, weight="equal"):
        self.score, self.n, self.buf, self.ex = score, top_n, int(top_n * buffer), top_n * exit_mult
        self.sma, self.cap, self.sched, self.weight = sma, cap, sched, weight

    def bind(self, P):
        self.P = P
        self.S = P.sig[self.score] if isinstance(self.score, str) else self.score
        self.bull = P.bull(self.sma)

    def decide(self, k, w, share, nav, force=False):
        """Target weights (dict) of the account for this book; None value = keep the holding as it is."""
        P = self.P
        stocks = {i: x for i, x in w.items() if i < P.ns}
        if not self.bull[k]:
            return {}
        s = self.S[k]
        ok = np.flatnonzero(P.elig[k] & np.isfinite(s))
        order = ok[np.argsort(-s[ok], kind="stable")]
        rank = {int(i): r + 1 for r, i in enumerate(order[:self.ex])}
        turn = P.month_turn[k] if self.sched == "monthturn" else k % 4 == self.sched
        lim = self.buf if turn else self.ex
        keep = [i for i in stocks if rank.get(i, 10 ** 9) <= lim]
        out = {i: None for i in keep}
        held = sum(stocks[i] for i in keep)
        if held > share * 1.25:
            out = {i: stocks[i] * share / held for i in keep}
            held = share
        slots = self.n - len(keep)
        if slots > 0 and share - held > 0.005:
            per = (share - held) / slots
            cnt = defaultdict(int)
            for i in keep:
                cnt[P.ind[i]] += 1
            px, new = P.C[P.weeks[k]], []
            for i in order:
                i = int(i)
                if len(new) >= slots:
                    break
                if i in out or px[i] * 1.0127 + FIXED > per * nav or (self.cap and cnt[P.ind[i]] >= self.cap):
                    continue
                new.append(i)
                cnt[P.ind[i]] += 1
            if new:
                if self.weight == "invvol":
                    v = 1 / np.maximum(P.vol[k][new], .005)
                    v = np.where(np.isfinite(v), v, np.nanmedian(v))
                    v /= v.sum()
                else:
                    v = np.full(len(new), 1 / len(new))
                out.update({i: (share - held) * x for i, x in zip(new, v)})
        return out


class AssetBook:
    """Follows a weight table (week x asset, see assets.py); trades every `every` weeks outside `band`."""

    def __init__(self, table, every=4, offset=0, band=0.25, **kw):
        self.table, self.every, self.offset, self.band, self.kw = table, every, offset, band, kw

    def bind(self, P):
        from research.arena import assets
        self.P = P
        self.W = assets.table(P, self.table, every=self.every, offset=self.offset, **self.kw)

    def decide(self, k, w, share, nav, force=False):
        P, t = self.P, self.W[k] * share
        mine = {i: x for i, x in w.items() if i >= P.ns}
        if mine and k % self.every != self.offset and not force:
            return {i: None for i in mine}
        out = {}
        for j in np.flatnonzero(t > 0.004):
            i, x = P.ns + int(j), float(t[j])
            out[i] = None if i in mine and abs(mine[i] - x) <= self.band * x else x
        return out


class Blend:
    """[(share, book), ...] in one account, plus optional risk controls on the whole account.

    refuge: when the market filter is off, the stock share moves into the asset book instead of cash.
    vol_target: scale down when the account's own 60-day volatility is above the target (never above 1).
    brake=(d, f): after a fall of d from the peak hold only f of the plan until the account recovers half of
    the fall or 26 weeks pass (the peak then restarts)."""

    def __init__(self, parts, vol_target=None, brake=None, refuge=False, name=""):
        self.parts, self.vt, self.brake, self.refuge, self.name = parts, vol_target, brake, refuge, name

    def bind(self, P):
        self.P, self.scale, self.peak, self.stopped, self.off = P, 1.0, 0.0, None, False
        for _, b in self.parts:
            b.bind(P)

    def decide(self, k, w, navs):
        nav, new = navs[-1], 1.0
        if self.vt and len(navs) > 60:
            r = np.diff(np.log(navs[-61:]))
            v = r.std() * np.sqrt(252) / max(self.scale, .2)
            new = min(1.0, self.vt / max(v, 1e-6))
        if self.brake:
            d, f = self.brake
            self.peak = max(self.peak, nav)
            dd = nav / self.peak - 1
            if self.stopped is None and dd <= -d:
                self.stopped = k
            elif self.stopped is not None and (dd > -d / 2 or k - self.stopped >= 26):
                self.stopped, self.peak = None, nav
            if self.stopped is not None:
                new = min(new, f)
        change = abs(new - self.scale) > 0.15 or (new == 1.0 and self.scale < 1.0)
        if change:
            old, self.scale = self.scale, max(new, .1) if new > 0 else 0.0
        out, moved, force = {}, 0.0, False
        if self.refuge:
            off = not self.parts[0][1].bull[k]                   # the stock book comes first
            force, self.off = off != self.off, off
            moved = self.parts[0][0] if off else 0.0
        for share, b in self.parts:
            share += moved if isinstance(b, AssetBook) else 0.0
            sub = w if len(self.parts) == 1 else {i: x for i, x in w.items() if (i < self.P.ns) == isinstance(b, StockBook)}
            t = b.decide(k, sub, share * self.scale, nav, force)
            if change and self.scale < old:
                t = {i: (sub[i] * self.scale / old if x is None else x) for i, x in t.items()}
            out.update(t)
        return out


# ----------------------------------------------------------------------------- account
class Tax:
    def __init__(self, on):
        self.on, self.lots = on, defaultdict(deque)
        self.g, self.cf_st, self.cf_lt = np.zeros(5), 0.0, 0.0        # eq st, eq lt, other st, other lt, interest

    def buy(self, i, q, p, r):
        self.lots[i].append([q, p, r])

    def sell(self, i, q, p, r, noneq, g=None):
        g, lots = self.g if g is None else g, self.lots[i]
        while q > 1e-9 and lots:
            lot = lots[0]
            x = min(q, lot[0])
            g[(2 if noneq else 0) + (r - lot[2] > 252)] += x * (p - lot[1])
            lot[0] -= x
            q -= x
            if lot[0] <= 1e-9:
                lots.popleft()

    def due(self, g):
        """Tax for one year; returns (tax, loss carried short, loss carried long)."""
        g = g.copy()
        st, lt = -self.cf_st, -self.cf_lt
        for j in (2, 0):                                   # short-term losses first against the highest rate
            use = min(max(g[j], 0), -st); g[j] -= use; st += use
        for a, b in ((0, 2), (2, 0), (0, 1), (0, 3), (2, 1), (2, 3), (1, 3), (3, 1)):
            if g[a] < 0 < g[b]:
                use = min(-g[a], g[b]); g[a] += use; g[b] -= use
        for j in (3, 1):
            use = min(max(g[j], 0), -st); g[j] -= use; st += use
            use = min(max(g[j], 0), -lt); g[j] -= use; lt += use
        tax = .20 * max(g[0], 0) + .125 * max(g[1] - 125_000, 0) + SLAB * max(g[2], 0) + .125 * max(g[3], 0) + SLAB * g[4]
        return tax, -st - min(g[0], 0) - min(g[2], 0), -lt - min(g[1], 0) - min(g[3], 0)

    def year_end(self):
        t, self.cf_st, self.cf_lt = self.due(self.g)
        self.g = np.zeros(5)
        return t


def run(strategy, start=DEV[0], end=DEV[1], tax=True, P=None, cost_mult=1.0, capital=CAPITAL, log=False):
    g = steps(strategy, start, end, tax, P or panel(), cost_mult, capital, log)
    while True:
        try:
            next(g)
        except StopIteration as x:
            return x.value


def steps(strategy, start, end, tax, P, cost_mult=1.0, capital=CAPITAL, log=False):
    """The account as a generator: yields (weights now, plan) at each week end, before the next prices are read.
    The artificial market uses this to let orders move the prices that follow."""
    strategy.bind(P)
    a = int(P.idx.searchsorted(pd.Timestamp(start)))
    b = len(P.idx) - 1 if end is None else int(P.idx.searchsorted(pd.Timestamp(end), side="right")) - 1
    ks = [k for k in range(len(P.weeks)) if a <= P.weeks[k] <= b]
    sh, cash, T = {}, capital, Tax(tax)
    nav = np.full(b - a + 1, np.nan)
    inv = np.zeros(b - a + 1)
    dc = (1 + CASH) ** (1 / 252) - 1
    pct, fixed = P.pct * cost_mult, FIXED * cost_mult
    trades, held_log, ntr = [], {}, 0
    plan, prev = None, a

    def sell(i, q, p, r):
        nonlocal cash, ntr
        cash += q * p * (1 - pct[i]) - fixed
        T.sell(i, q, p, r, P.noneq[i])
        ntr += 1
        if log:
            trades.append((P.idx[r], P.names[i], -q, p))
        if sh[i] - q < 1e-9:
            del sh[i]
        else:
            sh[i] -= q

    def mark(r0, r1):
        """Daily values for rows r0..r1 with fixed holdings; splits at 31 March to pay tax."""
        nonlocal cash
        while r0 <= r1:
            f = np.flatnonzero(P.fy_end[r0:r1 + 1]) if tax else []
            e = r0 + int(f[0]) if len(f) else r1
            n = np.arange(1, e - r0 + 2)
            c = cash * (1 + dc) ** n if cash > 0 else np.full(len(n), cash)
            T.g[4] += max(c[-1] - cash, 0)
            ii = list(sh)
            h = P.C[r0:e + 1, ii] @ np.array([sh[i] for i in ii]) if ii else np.zeros(len(n))
            nav[r0 - a:e - a + 1] = c + h
            inv[r0 - a:e - a + 1] = h / (c + h)
            cash = float(c[-1])
            if len(f):
                cash -= T.year_end()
                if cash < 0 and sh:                          # sell a slice of everything to pay the bill
                    fr = min(1.0, -cash * 1.03 / h[-1])
                    for i in list(sh):
                        sell(i, min(sh[i], np.ceil(sh[i] * fr)), P.C[e, i], e)
                nav[e - a] = cash + sum(q * P.C[e, i] for i, q in sh.items())
            r0 = e + 1

    for k in ks + [None]:
        r = b if k is None else int(P.weeks[k])
        if plan is not None and prev <= r:
            o = P.O[prev]
            px = lambda i: o[i] if np.isfinite(o[i]) else P.C[prev, i]
            v0 = cash + sum(q * px(i) for i, q in sh.items())
            buys = []
            for i in list(sh):
                if i not in plan:
                    sell(i, sh[i], px(i), prev)
                elif plan[i] is not None:
                    d = plan[i] * v0 - sh[i] * px(i)
                    if d < 0:
                        q = min(sh[i], np.floor(-d / px(i)))
                        if q > 0:
                            sell(i, q, px(i), prev)
                    else:
                        buys.append((i, d))
            buys += [(i, x * v0) for i, x in plan.items() if x is not None and i not in sh and np.isfinite(o[i] if i < P.ns else px(i))]
            need = sum(d for _, d in buys)
            scale = min(1.0, max(cash, 0) / need) if need > 0 else 0
            for i, d in buys:
                p = px(i)
                q = np.floor((min(d * scale, cash) - fixed) / (1 + pct[i]) / p)
                if q <= 0:
                    continue
                cash -= q * p * (1 + pct[i]) + fixed
                sh[i] = sh.get(i, 0) + q
                T.buy(i, q, p, prev)
                ntr += 1
                if log:
                    trades.append((P.idx[prev], P.names[i], q, p))
            plan = None
        mark(prev, r)
        prev = r + 1
        if k is None:
            break
        for i in list(sh):
            if r - P.last[r, i] >= 5 and i < P.ns:
                sell(i, sh[i], P.C[r, i], r)
        v = nav[r - a]
        w = {i: q * P.C[r, i] / v for i, q in sh.items()}
        if log:
            held_log[P.idx[r]] = {P.names[i]: round(x, 4) for i, x in w.items()}
        plan = strategy.decide(k, w, nav[:r - a + 1])
        yield w, plan
    dead = np.flatnonzero(nav <= capital * .01)               # wiped out by losses and fees: stays at 1%
    if len(dead):
        nav[dead[0]:] = capital * .01
    s = pd.Series(nav, P.idx[a:b + 1])
    end_value = nav[-1]
    if tax:                                                  # tax still owed if everything is sold on the last day
        g = T.g.copy()
        for i, q in list(sh.items()):
            T.sell(i, q, P.C[b, i], b, P.noneq[i], g)
        end_value -= max(T.due(g)[0], 0) if not len(dead) else 0
    return dict(nav=s, inv=inv, end_value=end_value, trades_yr=ntr / (len(nav) / 250), trades=trades, held=held_log)


# ----------------------------------------------------------------------------- how much does it hurt?
def pain(res) -> dict:
    n = res["nav"]
    v = n.to_numpy()
    yrs = (n.index[-1] - n.index[0]).days / 365.25
    dd = v / np.maximum.accumulate(v) - 1
    y = v[252::5] / v[:-252:5] - 1 if len(v) > 300 else np.array([np.nan])
    under, longest = 0, 0
    for x in dd < -1e-9:
        under = under + 1 if x else 0
        longest = max(longest, under)
    r = np.diff(v) / v[:-1]
    return dict(cagr=(res["end_value"] / v[0]) ** (1 / yrs) - 1, maxdd=dd.min(), U=np.where(y > 0, y, 2.25 * y).mean(),
                worst12m=y.min(), lose12m=(y < 0).mean(), under_yrs=longest / 250, ulcer=np.sqrt((dd ** 2).mean()),
                sharpe=(r.mean() * 252 - .06) / (r.std() * np.sqrt(252)) if r.std() > 0 else 0.0,
                trades_yr=res["trades_yr"], invested=float(np.mean(res["inv"])))
