"""Tests for filters.momentum_filter.MomentumFilter on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from filters.momentum_filter import MomentumFilter

N_DAYS = 12 * 21 + 30   # enough for the 12m lookback


def make_prices(close: dict) -> pd.DataFrame:
    """Build a (field, ticker) MultiIndex frame from {ticker: close array}."""
    n = max(len(v) for v in close.values())
    idx = pd.bdate_range("2023-01-02", periods=n)
    frames = {}
    for t, arr in close.items():
        s = pd.Series(np.nan, index=idx)
        s.iloc[n - len(arr):] = arr          # shorter series = later IPO
        frames[("Close", t)] = s
        frames[("Volume", t)] = pd.Series(1_000.0, index=idx)
    df = pd.DataFrame(frames)
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["field", "ticker"])
    return df


def geometric(n, daily):
    return 100.0 * (1 + daily) ** np.arange(n)


def test_returns_mode_ranks_stronger_trend_first():
    prices = make_prices({
        "WEAK":   geometric(N_DAYS, 0.0005),
        "STRONG": geometric(N_DAYS, 0.0020),
        "DOWN":   geometric(N_DAYS, -0.0010),
    })
    scores = MomentumFilter().apply(prices)
    assert scores.sort_values(ascending=False).index.tolist() == ["STRONG", "WEAK", "DOWN"]
    # sum of ordinal ranks over 4 lookbacks, negated
    assert scores["STRONG"] == -4
    assert scores["WEAK"] == -8
    assert scores["DOWN"] == -12


def test_score_is_negated_sum_of_ranks_with_mixed_periods():
    # A wins the short lookback, B wins the long ones
    n = N_DAYS
    a = np.concatenate([np.full(n - 21, 100.0), geometric(21, 0.01) * 1.0])
    b = geometric(n, 0.001)
    scores = MomentumFilter(params={"lookbacks": [1, 12]}).apply(make_prices({"A": a, "B": b}))
    # A: rank 1 (1m) + rank 2 (12m) = 3 ; B: rank 2 + rank 1 = 3
    assert scores["A"] == -3
    assert scores["B"] == -3


def test_ticker_with_too_little_history_is_nan():
    prices = make_prices({
        "OLD": geometric(N_DAYS, 0.001),
        "NEW": geometric(10, 0.05),          # < 1m of data
    })
    scores = MomentumFilter().apply(prices)
    assert np.isnan(scores["NEW"])
    assert scores["OLD"] == -4


def test_filter_mask_passes_non_nan():
    f = MomentumFilter()
    mask = f.filter(pd.Series([1.0, np.nan], index=["a", "b"]))
    assert mask.tolist() == [True, False]


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        MomentumFilter(params={"mode": "bogus"})


def test_missing_close_field_raises():
    prices = make_prices({"A": geometric(N_DAYS, 0.001)}).drop(columns="Close", level=0)
    with pytest.raises(KeyError):
        MomentumFilter().apply(prices)


@pytest.mark.parametrize("mode", ["sharpe", "sortino"])
def test_risk_modes_prefer_strong_noisy_uptrend(mode):
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, N_DAYS)
    strong = 100 * np.cumprod(1 + 0.003 + noise)
    weak = 100 * np.cumprod(1 - 0.001 + noise)
    scores = MomentumFilter(params={"mode": mode}).apply(
        make_prices({"STRONG": strong, "WEAK": weak})
    )
    assert scores["STRONG"] > scores["WEAK"]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known bug: rank_matrix.sum(axis=1, min_count=1) treats a missing "
        "lookback as contributing 0 rank, so a recent listing with only 1m/3m "
        "history gets a LOWER (better) sum-of-ranks than a ticker that beats "
        "it on every period it has. Missing periods should be penalised "
        "(e.g. worst rank) or averaged, not dropped."
    ),
)
def test_missing_long_lookbacks_should_not_improve_score():
    # LEADER, MID: full history, both rising.  YOUNG: only ~1m of history
    # and FALLING -- it is the worst of the three on the only period it has.
    leader = geometric(N_DAYS, 0.003)
    mid = geometric(N_DAYS, 0.0005)
    young = geometric(25, -0.002)
    scores = MomentumFilter().apply(
        make_prices({"LEADER": leader, "MID": mid, "YOUNG": young})
    )
    # Currently: LEADER = -(1+1+1+1) = -4, MID = -(2+2+2+2) = -8,
    # YOUNG = -(3) = -3  ->  the worst stock is ranked FIRST.
    assert scores["LEADER"] > scores["YOUNG"]
    assert scores["MID"] > scores["YOUNG"]
