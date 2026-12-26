"""Checks for the strategy lab: no look-ahead, money adds up, tax by hand, agreement with the old engine."""
import numpy as np
import pandas as pd
import pytest

from research.arena import data as D

pytestmark = pytest.mark.skipif(not D.SIG.exists(), reason="needs data/master/lab_* (python -m research.arena.data)")


def books():
    from research.arena.engine import AssetBook, Blend, StockBook
    return [Blend([(1, StockBook("res_sortino", 10, sma=100))]),
            Blend([(.5, StockBook("residual", 10)), (.5, AssetBook("rotation"))], vol_target=.12, brake=(.1, .5), refuge=True),
            Blend([(1, AssetBook("trend"))]), Blend([(1, AssetBook("riskparity"))])]


def cut_panel(P, date):
    from research.arena.engine import Panel
    z = np.load(D.SIG, allow_pickle=False)
    q = Panel(pd.read_parquet(D.STOCKS).loc[:date], pd.read_parquet(D.ASSETS).loc[:date], {k: z[k] for k in z.files},
              pd.read_parquet(D.M / "lab_index.parquet").loc[:date])
    return q


def test_backtest_has_no_lookahead():
    from research.arena.engine import panel, run
    P = panel()
    Q = cut_panel(P, "2015-06-19")
    for a, b in zip(books(), books()):
        x = run(a, "2009-01-01", "2015-06-19", P=P)["nav"]
        y = run(b, "2009-01-01", "2015-06-19", P=Q)["nav"]
        np.testing.assert_allclose(x.to_numpy(), y.to_numpy(), rtol=1e-9)


def test_signals_are_causal():
    s = pd.read_parquet(D.STOCKS)
    c = s["Close"].iloc[:, ::12].astype(float).loc["2005":"2013"]
    el, vol = c.notna(), pd.DataFrame(np.random.default_rng(0).random(c.shape), c.index, c.columns)
    n = int(np.searchsorted(c.index, pd.Timestamp("2012-06-29"))) + 1
    from research.resmom.engine import week_ends
    assert n - 1 in week_ends(c.index)
    a, b = D.signals(c, el, vol)[0], D.signals(c.iloc[:n], el.iloc[:n], vol.iloc[:n])[0]
    for k in a:
        assert b[k].iloc[-1].notna().sum() > 5, k
        np.testing.assert_allclose(a[k].iloc[n - 1].to_numpy(float), b[k].iloc[-1].to_numpy(float), rtol=1e-4, atol=1e-6, err_msg=k)


def test_money_adds_up():
    """Rebuild the final account value from the trade list alone."""
    from research.arena.engine import CASH, FIXED, PCT_ETF, PCT_STOCK, panel, run
    P = panel()
    res = run(books()[1], "2012-01-01", "2016-12-30", tax=False, P=P, log=True)
    dc, cash, sh = (1 + CASH) ** (1 / 252) - 1, 50_000.0, {}
    by = {}
    for d, a, q, p in res["trades"]:
        by.setdefault(d, []).append((a, q, p))
    for d in res["nav"].index:
        late = []
        for a, q, p in by.get(d, []):
            pct = PCT_ETF if a in P.asset_names else PCT_STOCK
            cash -= q * p + abs(q) * p * pct + FIXED
            sh[a] = sh.get(a, 0) + q
        cash *= 1 + dc
        value = cash + sum(q * P.C[P.idx.get_loc(d), P.names.index(a)] for a, q in sh.items() if q)
        assert abs(value / res["nav"][d] - 1) < 2e-3, d
    assert min(sh.values()) >= 0


def test_tax_by_hand():
    from research.arena.engine import Tax
    t = Tax(True)
    t.buy(0, 10, 100, 0); t.sell(0, 10, 200, 100, False)           # Rs 1,000 short-term equity gain
    assert t.year_end() == pytest.approx(200)
    t.buy(1, 10, 100, 0); t.sell(1, 10, 50, 100, False)            # Rs 500 loss is carried forward ...
    assert t.year_end() == 0
    t.buy(0, 10, 100, 0); t.sell(0, 10, 200, 100, False)
    assert t.year_end() == pytest.approx(100)                      # ... and set off next year
    t.buy(2, 10, 100, 0); t.sell(2, 10, 200, 300, True)            # gold held over a year: 12.5%
    assert t.year_end() == pytest.approx(125)
    t.buy(3, 10, 100, 0); t.sell(3, 10, 200, 300, False)           # long-term equity below Rs 1.25 lakh: nil
    assert t.year_end() == 0


def test_agrees_with_the_residual_momentum_engine():
    from research.arena.engine import Blend, StockBook, panel, run
    from research.resmom import engine as old, markets
    P = panel()
    s = pd.read_parquet(D.STOCKS).loc[:D.ETF_END].astype(float)
    score = np.full((len(P.idx), P.ns), np.nan)
    el = np.zeros(score.shape, bool)
    score[P.weeks], el[P.weeks] = P.sig["residual"], P.elig
    f = lambda a: pd.DataFrame(a, s.index, P.stock_names)
    cfg = old.Config(top_n=15, buffer=30, exit_rank=60, sma=100, max_per_industry=3)
    o = old.metrics(old.backtest(s["Close"], s["Open"], f(el), cfg, "2007-01-01", "2020-12-31", score=f(score),
                                 mkt_index=P.index["n500"], industry=dict(zip(P.stock_names, P.ind))).nav)
    from research.arena.engine import pain
    n = pain(run(Blend([(1, StockBook("residual", sched="monthturn"))]), tax=False))
    print(o["cagr"], n["cagr"], o["maxdd"], n["maxdd"])
    assert abs(o["cagr"] - n["cagr"]) < .02 and abs(o["maxdd"] - n["maxdd"]) < .05


def test_artificial_market_scores_match_the_real_ones():
    """The fast one-row formulas used inside the artificial market equal the full signal code."""
    from research.arena.market import week_scores
    g = np.random.default_rng(3)
    idx = pd.bdate_range("2020-01-06", periods=760)                 # ends on a Friday
    while idx[-1].dayofweek != 4:
        idx = pd.bdate_range("2020-01-06", periods=len(idx) + 1)
    m = g.normal(.0004, .01, len(idx))
    C = pd.DataFrame(100 * np.exp(np.cumsum(m[:, None] + g.normal(0, .015, (len(idx), 40)), 0)), idx, [f"S{i}" for i in range(40)])
    full = D.signals(C, C.notna())[0]
    fast, _ = week_scores(C.to_numpy()[-757:], np.zeros(40))
    for k in ("residual", "res_sortino", "res_sharpe", "mom12", "lowvol", "ma_cross", "breakout", "reversal1w_uptrend"):
        b = full[k].iloc[-1].to_numpy(float)
        assert np.isfinite(b).any(), k
        np.testing.assert_allclose(fast[k], b, rtol=2e-3, atol=1e-5, err_msg=k)
