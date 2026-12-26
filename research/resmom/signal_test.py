"""Does ranking by Sharpe or Sortino beat the residual momentum score? Only the score changes.

    python -m research.resmom.signal_test

Signals, all on the same 231 days (past 252 trading days without the latest 21), same clipped
daily log returns, same eligible stocks:
  residual      current score: unexplained return / 3-year residual volatility
  plain         12-1 return
  sharpe        mean daily return above cash / its standard deviation
  sortino       mean daily return above cash / downside deviation (all days, gains count as 0)
  res_sharpe    the same ratio on the unexplained daily returns (one beta, known on the day)
  res_sortino   the same, with downside deviation

Switch rule, fixed before the first run: on the Nifty 500 in 2007-2020, a signal replaces
`residual` only if, over the 48 settings, it has the higher `robust` score in at least two thirds of
them, a higher median `robust`, and a median worst drop that is no deeper. 2021 onwards has been
looked at before, so it is only a consistency check. Writes output/resmom/signal_test/ only.
"""
from __future__ import annotations

import json
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from research.resmom import markets
from research.resmom.engine import Config, backtest, metrics, week_ends
from research.resmom.study import DEV_END, HOLD_START, OUT as RES, START, equal_weight, grid

OUT = RES / "signal_test"
SIGNALS = ["residual", "plain", "sharpe", "sortino", "res_sharpe", "res_sortino"]
LOOK, SKIP, BETA = 252, 21, 756
N = LOOK - SKIP
N500 = dict(top_n=15, buffer=30, sma=100, max_per_industry=3, exit_rank=60)    # live until 2026-12-26
FLOOR = 1e-3                    # smallest daily deviation, so a stale price cannot get a huge score


def scores(close, elig, base, cash_rate, rows=None):
    """Score frames; filled only on week-end rows (the backtest reads no others)."""
    lr = np.log(close).diff()
    lr = lr.where(np.isfinite(lr)).clip(-0.4, 0.4)
    mkt = lr.where(elig).mean(axis=1)
    mp = int(BETA * 0.6)
    beta = lr.rolling(BETA, min_periods=mp).cov(mkt).div(mkt.rolling(BETA, min_periods=mp).var(), axis=0).to_numpy()
    X, M, ok = lr.to_numpy(), mkt.to_numpy()[:, None], np.isfinite(base.to_numpy(float))
    out = {k: np.full(X.shape, np.nan) for k in SIGNALS[2:]}
    for t in (week_ends(close.index) if rows is None else rows):
        a, b = t - SKIP - N + 1, t - SKIP + 1
        if a < 1:
            continue
        for pre, d in (("", X[a:b] - cash_rate / 252), ("res_", X[a:b] - beta[t] * M[a:b])):
            n = np.isfinite(d).sum(0)
            n = np.where((n >= int(N * 0.9)) & ok[t], n, np.nan)
            mean = np.nansum(d, 0) / n
            sd = np.sqrt(np.nansum((d - mean) ** 2, 0) / (n - 1))
            dn = np.sqrt(np.nansum(np.minimum(d, 0) ** 2, 0) / n)
            out[pre + "sharpe"][t] = mean / np.maximum(sd, FLOOR) * np.sqrt(252)
            out[pre + "sortino"][t] = mean / np.maximum(dn, FLOOR) * np.sqrt(252)
    return {k: pd.DataFrame(v, close.index, close.columns) for k, v in out.items()}


def prepare(u):
    d = dict(markets.load(u))
    base = d.pop("score_residual")
    d["s"] = {"residual": base, "plain": d.pop("score_plain").where(base.notna()),
              **scores(d["close"], d["elig"], base, markets.MARKETS[u]["cash_rate"])}
    with open(OUT / f"{u}.pkl", "wb") as f:
        pickle.dump(d, f, protocol=5)
    # look-ahead check: rebuild one past week end from truncated prices
    we = week_ends(d["close"].index)
    t = int(we[int(len(we) * 0.7)])
    c, e = d["close"].iloc[:t + 1], d["elig"].iloc[:t + 1]
    cut = scores(c, e, base.iloc[:t + 1], markets.MARKETS[u]["cash_rate"], [t])
    for k, v in cut.items():
        np.testing.assert_allclose(v.iloc[t], d["s"][k].iloc[t], rtol=1e-6, atol=1e-9)
        assert v.iloc[t].notna().sum() > 3
    return u


_D = {}


def run(job):
    u, sig, cfg, a, b = job
    if u not in _D:
        _D.clear()
        with open(OUT / f"{u}.pkl", "rb") as f:
            _D[u] = pickle.load(f)
    d = _D[u]
    r = backtest(d["close"], d["open"], d["elig"], Config(**{**markets.costs(u), **cfg}), start=a, end=b,
                 score=d["s"][sig], mkt_index=d["index"], industry=d["industry"])
    x = r.nav.pct_change().dropna() - 0.06 / 252
    dn = np.sqrt((x.clip(upper=0) ** 2).mean())
    return {"universe": u, "signal": sig, "period": "dev" if b else "later", **cfg,
            **metrics(r.nav, r.trades, r.invested), "sortino": x.mean() / dn * np.sqrt(252)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    frozen = {u: {k: v for k, v in c.items() if k not in ("name", "signal", "_warning")}
              for u, c in json.loads((RES.parents[1] / "research/resmom/config.json").read_text())["markets"].items()}
    frozen["n500"] = N500                               # the settings this test was run with
    jobs, gj = [], []
    for u in frozen:
        for s in SIGNALS:
            jobs += [(u, s, frozen[u], START[u], DEV_END), (u, s, frozen[u], HOLD_START, None)]
    sets = [{k: v for k, v in c.items() if k != "signal"} for c in grid("n500") if c["signal"] == "residual"]
    gj = [("n500", s, c, START["n500"], DEV_END) for c in sets for s in SIGNALS]
    with Pool(5) as p:
        p.map(prepare, list(frozen))
    print(f"scores ready {time.time() - t0:.0f}s", flush=True)
    gate = [run(("n500", "residual", frozen["n500"], a, b)) for a, b in ((START["n500"], DEV_END), (HOLD_START, None))]
    print("GATE", [(round(g["cagr"], 3), round(g["maxdd"], 3)) for g in gate], flush=True)
    assert abs(gate[0]["cagr"] - .25) < .005 and abs(gate[1]["cagr"] - .286) < .005, "baseline not reproduced"
    _D.clear()
    with Pool(min(10, os.cpu_count() or 4)) as p:
        fr = pd.DataFrame(p.map(run, jobs, chunksize=6))
        g = pd.DataFrame(p.map(run, gj, chunksize=6))
    fr.to_csv(OUT / "frozen.csv", index=False)
    g.to_csv(OUT / "grid.csv", index=False)
    pd.set_option("display.width", 200)
    f3 = lambda x: f"{x:.3f}"
    print(fr[["universe", "period", "signal", "cagr", "maxdd", "sharpe", "sortino", "worst_year", "robust", "trades_yr"]]
          .sort_values(["universe", "period"], kind="stable").to_string(index=False, float_format=f3))
    for u in frozen:
        e = [metrics(equal_weight(u, a, b)) for a, b in ((START[u], DEV_END), (HOLD_START, None))]
        print("equal weight", u, [(round(x["cagr"], 3), round(x["maxdd"], 3), round(x["sharpe"], 2)) for x in e])
    key = ["top_n", "buffer", "sma", "max_per_industry"]
    pv = {m: g.pivot_table(index=key, columns="signal", values=m)[SIGNALS] for m in ("robust", "maxdd", "cagr", "sharpe", "sortino")}
    print(f"\nN500 2007-2020, {len(sets)} settings: medians")
    print(pd.DataFrame({m: v.median() for m, v in pv.items()}).to_string(float_format=f3))
    print("share of settings better than residual")
    print(pd.DataFrame({m: v.gt(v["residual"], axis=0).mean() for m, v in pv.items()}).to_string(float_format=f3))
    with open(OUT / "n500.pkl", "rb") as f:
        d = pickle.load(f)
    e = d["elig"].iloc[-1] & d["close"].iloc[-1].notna()
    hist = d["close"].notna().sum() >= int(BETA * 0.6)
    last = {k: v.iloc[-1].where(e & hist).dropna().sort_values(ascending=False) for k, v in d["s"].items()}
    print("\nTODAY", d["close"].index[-1].date(), {k: len(v) for k, v in last.items()})
    print(pd.DataFrame({k: [f"{i[:-3]} {x:.2f}" for i, x in v.head(15).items()] for k, v in last.items()}).to_string())
    top = set(last["residual"].index[:15])
    print("top-15 overlap with residual", {k: len(top & set(v.index[:15])) for k, v in last.items()})
    for u in frozen:
        (OUT / f"{u}.pkl").unlink()
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
