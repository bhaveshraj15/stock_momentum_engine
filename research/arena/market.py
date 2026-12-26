"""Artificial stock market: strategy agents trade in it and their orders move the prices.

    python -m research.arena.market            # 6 kinds of market x 12 seeds -> output/arena/market.csv, market_view.npz

100 invented stocks plus a gold-like and a foreign-index-like asset, daily prices, 3 years of history and
then 10 years of trading. How a price is made:
  common market move (regimes, volatility that clusters, fat tails) x the stock's beta
  + slow news about the company that other investors absorb only gradually (this creates momentum)
  + trend chasers who push recent winners further, and value buyers who pull prices back
  + the agents' own orders: each agent stands for a crowd with CROWD of the market's value
It is a stress test. Which agent wins depends on these assumptions, so it never picks the strategy.
"""
from __future__ import annotations

import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from research.arena.engine import NON_EQUITY, PCT_ETF, PCT_STOCK, AssetBook, Blend, StockBook, pain, steps
from research.resmom.universe import ROOT

OUT = ROOT / "output" / "arena"
N, HIST, YEARS, WARM = 100, 756, 10, 757
CROWD = 0.0005         # an order moves its stock about 0.3% on top of normal costs; 'crowded' is 12 times that
NEWS, PULL, CHASE, BOUNCE = .30, .008, .003, .13      # tuned only to match facts() of the real Nifty 500, never to help an agent
SCENARIOS = {"normal": "Normal ups and downs", "boom": "Long boom", "crash": "2008-style crash", "choppy": "Sideways and choppy",
             "bubble": "Bubble that bursts", "crowded": "Everyone copies momentum"}
CORE = ("NIFTY50", "GOLD", "NASDAQ100")


def agents():
    st = lambda sc, **k: StockBook(sc, 15, **{"sma": 100, **k})
    core = lambda names=CORE: AssetBook("static", every=52, names=names)
    return {"calm_mix": Blend([(.7, st("res_sharpe")), (.3, core())], vol_target=.12, brake=(.10, .5)),
            "lowest_risk_mix": Blend([(.7, st("res_lowvol")), (.3, core())], vol_target=.12),
            "current_stocks": Blend([(1, st("residual", sched="monthturn"))]),
            "plain_momentum": Blend([(1, st("mom12", sma=0))]),
            "ma_cross": Blend([(1, st("ma_cross", sma=0))]),
            "breakout": Blend([(1, st("breakout", sma=0))]),
            "dip_buyer": Blend([(1, st("reversal1w_uptrend", sma=0))]),
            "low_volatility": Blend([(1, st("lowvol", sma=0))]),
            "random_picker": Blend([(1, st("random", sma=0))]),
            "thirds": Blend([(1, core())]), "nifty": Blend([(1, core(("NIFTY50",)))]), "gold": Blend([(1, core(("GOLD",)))])}


MOMENTUM = {"current_stocks", "plain_momentum", "ma_cross", "breakout", "calm_mix"}


def week_scores(C, rng_state):
    """Same formulas as data.signals, for the last row of the price window C only."""
    lr = np.clip(np.diff(np.log(C), axis=0), -.4, .4)
    m = lr.mean(1)
    L, M = lr[-756:], m[-756:]
    md = M - M.mean()
    var_m = md @ md / (len(M) - 1)
    beta = md @ (L - L.mean(0)) / (len(M) - 1) / var_m
    resvar = np.maximum(L.var(0, ddof=1) - beta ** 2 * var_m, 1e-10)
    A, B = lr[-252:-21], m[-252:-21]
    residual = (A.sum(0) - beta * B.sum()) / np.sqrt(resvar * 231)
    d = A - beta * B[:, None]
    p = C[-1]
    vol12 = lr[-252:].std(0, ddof=1)
    rk = lambda x: (np.argsort(np.argsort(x)) + 1) / len(x)
    ma50, ma200 = C[-50:].mean(0), C[-200:].mean(0)
    nan = np.nan
    return {"residual": residual, "res_sortino": d.mean(0) / np.maximum(np.sqrt((np.minimum(d, 0) ** 2).mean(0)), 1e-3),
            "res_sharpe": d.mean(0) / np.maximum(d.std(0), 1e-3), "res_lowvol": rk(residual) + rk(-vol12), "mom12": C[-22] / C[-253] - 1, "lowvol": -vol12,
            "ma_cross": np.where(ma50 > ma200, ma50 / ma200 - 1, nan),
            "breakout": np.where(p >= C[-55:].max(0) * .98, (p / C[-127] - 1) / lr[-126:].std(0, ddof=1), nan),
            "reversal1w_uptrend": np.where(p > ma200, 1 - p / C[-6], nan), "random": rng_state}, vol12


class SimPanel:
    """Looks like engine.Panel, but its arrays are filled in while the market runs."""

    def __init__(self, T):
        self.idx = pd.bdate_range("2030-01-01", periods=T)
        self.ns, self.na = N, 3
        self.stock_names, self.asset_names = [f"S{i:03d}" for i in range(N)], list(CORE)
        self.names = self.stock_names + self.asset_names
        self.C, self.O = np.full((T, N + 3), np.nan), np.full((T, N + 3), np.nan)
        self.A = np.ones((T, 3))                                  # static mixes only need "exists"
        self.weeks = np.arange(4, T, 5)
        K = len(self.weeks)
        self.elig, self.vol = np.zeros((K, N), bool), np.full((K, N), np.nan)
        self.sig = {k: np.full((K, N), np.nan) for k in ("residual", "res_sortino", "res_sharpe", "res_lowvol", "mom12", "lowvol", "ma_cross",
                                                         "breakout", "reversal1w_uptrend", "random")}
        self.ind = np.array([f"I{i % 20}" for i in range(N)])
        self.last = np.broadcast_to(np.arange(T)[:, None], self.C.shape)
        self.month_turn = np.isin(self.weeks, pd.Series(np.arange(T), self.idx).groupby(self.idx.to_period("M")).max().to_numpy())
        self.pct = np.r_[np.full(N, PCT_STOCK), np.full(3, PCT_ETF)]
        self.noneq = np.array([n in NON_EQUITY for n in self.names])
        fy = self.idx.year + (self.idx.month >= 4)
        self.fy_end = np.r_[fy[1:] != fy[:-1], False]
        self._bull = {0: np.ones(K, bool), 100: np.ones(K, bool)}

    def bull(self, sma, which=None):
        return self._bull[sma]


def common_move(kind, T, g):
    """Daily market log returns: regimes + clustered volatility + fat tails, with the scenario on top."""
    mu, vol = np.empty(T), np.empty(T)
    state = 1
    for t in range(T):
        if g.random() < (1 / 380 if state else 1 / 110):
            state ^= 1
        mu[t], vol[t] = (.21, .135) if state else (-.24, .24)
    s = HIST + int(g.integers(500, 1100))
    if kind == "boom":
        mu, vol = np.full(T, .20), np.full(T, .14)
    elif kind == "choppy":
        t, sg = 0, 1
        while t < T:
            n = int(g.integers(35, 95))
            mu[t:t + n], vol[t:t + n] = sg * .45 + .02, .17
            t, sg = t + n, -sg
    elif kind == "crash":
        mu[s:s + 230], vol[s:s + 230] = -.95, .36
        mu[s + 230:s + 400], vol[s + 230:s + 400] = .65, .28
    elif kind == "bubble":
        mu[s - 400:s], vol[s - 400:s] = .38, .15
        mu[s:s + 260], vol[s:s + 260] = -.60, .30
    h, r = 1.0, np.empty(T)
    for t in range(T):
        z = g.standard_t(5) / np.sqrt(5 / 3)
        sd = vol[t] / np.sqrt(252) * np.sqrt(h)
        r[t] = mu[t] / 252 + sd * z
        h = .03 + .87 * h + .10 * h * z * z
        h = min(h, 6)
    return r, s


def simulate(a):
    kind, seed = a
    g = np.random.default_rng([seed, list(SCENARIOS).index(kind)])
    T = HIST + 250 * YEARS + 1
    P = SimPanel(T)
    m, s = common_move(kind, T, g)
    beta = np.clip(g.normal(1, .25, N), .4, 1.7)
    ivol = np.exp(g.normal(np.log(.018), .25, N))
    news = np.zeros(N)
    fast = np.zeros(N)                                            # overreaction to one day's noise, gone in about a week
    dev = np.zeros(N)                                             # price minus fair value (log)
    p = np.log(g.uniform(60, 900, N))
    p0 = p.copy()
    gold = m * -.08 + g.standard_t(5, T) / 1.29 * .15 / 15.87 + .085 / 252
    fx = m * .35 + g.standard_t(5, T) / 1.29 * .17 / 15.87 + .09 / 252
    if kind in ("crash", "bubble"):
        fx[s:s + 230] -= .30 / 252
        gold[s:s + 230] += .15 / 252
    A = np.exp(np.cumsum(np.c_[gold, fx], 0)) * [60, 100]
    team = agents()
    size = {n: CROWD * ((12 if n in MOMENTUM else 1) if kind == "crowded" else 1) for n in team}
    first = P.weeks[P.weeks >= WARM][0]
    runs = {n: steps(b, P.idx[first], None, True, P) for n, b in team.items()}
    done, rnd, push, wt = {}, g.standard_normal(N), np.zeros(N), {}
    chase = 3 * CHASE if kind == "bubble" else CHASE
    logs = np.empty((T, N))
    for t in range(T):
        news = news * (1 - 1 / 170) + g.standard_normal(N) * NEWS / 252 * np.sqrt(2 / 170)     # slow company news (yearly drift)
        eps = g.standard_t(4, N) / np.sqrt(2) * ivol * (1 + 4 * abs(m[t]))
        trend = (logs[t - 1] - logs[t - 64] - (logs[t - 1] - logs[t - 64]).mean()) if t > 64 else 0
        if kind == "bubble" and s < t < s + 200:
            trend = -trend                                        # the winners are dumped first
        extra = chase * np.clip(trend, -.5, .5) - PULL * dev - .2 * fast + push     # push: Monday's opening gap, paid by the agents themselves
        r = beta * m[t] + news + eps + extra - ivol ** 2 / 2
        dev += extra + .2 * fast + eps * .3
        fast = .8 * fast + BOUNCE * eps
        prev, p = p, p + np.clip(r, -.35, .35)
        logs[t] = p
        P.C[t, :N], P.C[t, N + 1:] = np.exp(p), A[t]
        P.O[t, :N] = np.exp(prev + push + .3 * (p - prev - push))
        push = np.zeros(N)
        P.C[t, N] = 100 * np.exp(logs[t] - p0).mean() if t == 0 else P.C[t - 1, N] * (P.C[t, :N] / P.C[t - 1, :N]).mean()
        P.O[t, N:] = P.C[t, N:] if t == 0 else P.C[t - 1, N:] * (P.C[t, N:] / P.C[t - 1, N:]) ** .3
        if t % 5 != 4:
            continue
        k = t // 5
        push = np.zeros(N)
        if t < WARM:
            continue
        rnd = .97 * rnd + .243 * g.standard_normal(N)
        sc, P.vol[k] = week_scores(P.C[t - WARM + 1:t + 1, :N], rnd)
        for n, v in sc.items():
            P.sig[n][k] = v
        P.elig[k] = True
        P._bull[100][k] = P.C[t, N] > P.C[t - 99:t + 1, N].mean()
        for n, x in list(runs.items()):
            try:
                w, plan = next(x)
            except StopIteration as e:
                done[n] = e.value
                continue
            tgt = {i: (w[i] if v is None else v) for i, v in plan.items()}
            for i in set(tgt) | set(w):
                if i < N:
                    push[i] += (tgt.get(i, 0) - w.get(i, 0)) * size[n] * N
        push = np.clip(push, -.12, .12)
    for n, x in runs.items():
        while n not in done:
            try:
                next(x)
            except StopIteration as e:
                done[n] = e.value
    rows = [dict(kind=kind, seed=seed, agent=n, **pain(r)) for n, r in done.items()]
    nav = np.stack([done[n]["nav"].to_numpy()[::5] for n in team]).astype(np.float32)
    R = np.diff(logs, axis=0)
    mk = np.diff(np.log(P.C[:, N]))
    return rows, nav, facts(R, mk)


def facts(R, mk):
    """How real does it look? The same numbers are computed on Nifty 500 history."""
    ac = lambda x, l: np.corrcoef(x[:-l], x[l:])[0, 1]
    ok = [j for j in range(R.shape[1]) if np.isfinite(R[:, j]).all()]
    X = R[:, ok]
    z = (X - X.mean(0)) / X.std(0)
    c = np.corrcoef(X[:, :80].T)
    q = [X[t - 252:t - 21].sum(0) for t in range(252, len(X) - 21, 21)]
    f = [X[t:t + 21].sum(0) for t in range(252, len(X) - 21, 21)]
    top = [y[x >= np.quantile(x, .8)].mean() - y.mean() for x, y in zip(q, f)]
    wk = [(lambda x, y: y[x <= np.quantile(x, .2)].mean() - y.mean())(X[t - 5:t].sum(0), X[t + 1:t + 6].sum(0)) for t in range(10, len(X) - 6, 5)]
    return dict(market_vol=mk.std() * 15.87, stock_vol=np.median(X.std(0)) * 15.87, fat_tails=float(np.median((z ** 4).mean(0))),
                market_fat_tails=float((((mk - mk.mean()) / mk.std()) ** 4).mean()), correlation=float(np.median(c[np.triu_indices(len(c), 1)])),
                week_reversal_edge_yr=float(np.mean(wk) * 50), vol_clustering=float(np.mean([ac(abs(mk), l) for l in range(1, 21)])), momentum_edge_yr=float(np.mean(top) * 12))


def real_facts():
    from research.arena.engine import panel
    P = panel()
    a = int(P.idx.searchsorted(pd.Timestamp("2013-01-01")))
    C = P.C[a:, :P.ns]
    C = C[:, np.isfinite(C).all(0) & P.elig[-1]]
    return facts(np.clip(np.diff(np.log(C), axis=0), -.4, .4), np.diff(np.log(P.index["n500"].to_numpy()[a:])))


if __name__ == "__main__":
    t0, seeds = time.time(), int(sys.argv[1]) if len(sys.argv) > 1 else 12
    J = [(k, s) for s in range(seeds) for k in SCENARIOS]
    with Pool(5) as p:
        real = p.apply_async(real_facts)
        res = p.map(simulate, J, chunksize=1)
        real = real.get()
    df = pd.DataFrame([r for x in res for r in x[0]])
    df.to_csv(OUT / "market.csv", index=False)
    np.savez_compressed(OUT / "market_view.npz", agents=np.array(list(agents())), kinds=np.array(list(SCENARIOS)),
                        **{f"{k}_{s}": x[1] for (k, s), x in zip(J, res)})
    F = pd.DataFrame([dict(kind=k, **x[2]) for (k, s), x in zip(J, res)]).groupby("kind").median()
    F.loc["REAL Nifty 500"] = real
    F.to_csv(OUT / "market_facts.csv")
    print(F.round(3).to_string())
    pd.set_option("display.width", 200)
    for c in ("cagr", "maxdd", "U"):
        print(c); print(df.pivot_table(index="agent", columns="kind", values=c, aggfunc="median")[list(SCENARIOS)].round(3).to_string())
    print(round(time.time() - t0), "s")
