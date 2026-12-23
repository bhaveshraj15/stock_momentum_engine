"""Look-ahead test for research/resmom: results up to a date must not depend on later data."""
import numpy as np
import pandas as pd
import pytest

from research.resmom import study as S
from research.resmom.engine import Config, backtest, residual_scores

pytestmark = pytest.mark.skipif(not S.PRICES.exists(), reason="needs data/master/resmom_prices.parquet")


@pytest.mark.parametrize("cfg", [dict(signal="residual", top_n=10, buffer=20, exit_rank=40, sma=100, max_per_industry=3),
                                 dict(signal="plain", top_n=8, buffer=24, exit_rank=32, sma=0)])
def test_no_lookahead(cfg):
    d = S.load("n100")
    cut = "2015-06-30"
    m = d["close"].index <= cut
    full = backtest(d["close"], d["open"], d["elig"], Config(**cfg), start="2009-01-01", end="2015-06-19",
                    mkt_index=d["index"], industry=d["industry"])
    trunc = backtest(d["close"][m], d["open"][m], d["elig"][m], Config(**cfg), start="2009-01-01", end="2015-06-19",
                     mkt_index=d["index"][m], industry=d["industry"])
    pd.testing.assert_series_equal(full.nav, trunc.nav, rtol=1e-9)
    assert len(full.trades) == len(trunc.trades)


def test_scores_causal():
    d = S.load("n50")
    c, e = d["close"], d["elig"]
    m = c.index <= "2018-03-30"
    a = residual_scores(c, e)[0].loc[:"2018-03-30"]
    b = residual_scores(c[m], e[m])[0]
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-6, atol=1e-9, equal_nan=True)


def test_missing_last_close_is_not_a_sale():
    """A held stock with one missing close must not be sold as 'delisted'."""
    d = S.load("n100")
    cfg = Config(signal="residual", top_n=10, buffer=20, exit_rank=40, sma=0)
    end = "2019-06-28"
    m = d["close"].index <= end
    c = d["close"][m].copy()
    base = backtest(c, d["open"][m], d["elig"][m], cfg, start="2012-01-01", mkt_index=d["index"][m])
    held = list(base.holdings)[0]
    c.iloc[-1, c.columns.get_loc(held)] = np.nan
    res = backtest(c, d["open"][m], d["elig"][m], cfg, start="2012-01-01", mkt_index=d["index"][m])
    last_day = res.trades[res.trades.date == c.index[-1]]
    assert held not in set(last_day.asset)
    assert held in res.holdings
