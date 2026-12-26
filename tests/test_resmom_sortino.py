"""The Sortino version of the residual score, on made-up prices (no price files needed)."""
import numpy as np
import pandas as pd

from research.resmom.engine import sortino_scores


def prices(days=1000, n=8):
    g = np.random.default_rng(0)
    r = g.normal(0.0005, 0.01, (days, 1)) * g.uniform(0.5, 1.5, n) + g.normal(0, 0.015, (days, n))
    c = pd.DataFrame(100 * np.exp(r.cumsum(0)), pd.bdate_range("2015-01-01", periods=days), [f"S{i}" for i in range(n)])
    return c, c.notna()


def test_matches_a_calculation_by_hand():
    c, e = prices()
    lr = np.diff(np.log(c.to_numpy()), axis=0)
    m = lr.mean(1)
    past, last3y = slice(-252, -21), slice(-756, None)

    def sortino(x):
        x = x[past] - 0.06 / 252
        return x.mean() / np.sqrt((np.minimum(x, 0) ** 2).mean()) * np.sqrt(252)
    got = sortino_scores(c, e).iloc[-1]
    for i, s in enumerate(c.columns):
        cov = np.cov(lr[last3y, i], m[last3y])
        beta = cov[0, 1] / cov[1, 1]
        own = np.sqrt(cov[0, 0] - beta ** 2 * cov[1, 1])
        np.testing.assert_allclose(got[s], (sortino(lr[:, i]) - beta * sortino(m)) / own, rtol=1e-6)


def test_no_lookahead():
    c, e = prices()
    np.testing.assert_allclose(sortino_scores(c, e).iloc[:900], sortino_scores(c.iloc[:900], e.iloc[:900]), rtol=1e-6)
