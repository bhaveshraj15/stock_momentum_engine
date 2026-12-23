"""The live picker's order logic must reproduce research/sim.py (drift, whole shares)."""
from pathlib import Path

import numpy as np
import pytest

from weekly_picker import decide, signal_config

MASTER = Path(__file__).resolve().parent.parent / "data" / "master" / "dax40_cur.parquet"


def test_decide_keeps_within_sell_rank_and_fills_slots():
    ranked = ["A", "B", "C", "D", "E"]
    price = {t: 10.0 for t in ranked + ["X"]}
    plan = decide(ranked, price, {"D": 5, "X": 2}, cash=100, top_n=2, sell_rank=4,
                  pct=0.0, fixed=0.0)
    assert plan.keeps == ["D"]            # rank 4 <= sell_rank -> kept
    assert plan.sells == {"X": 2}         # not ranked -> sold
    assert plan.buys == {"A": 12}         # (100 + 20) / 1 slot / 10


def test_decide_raises_without_price_for_holding():
    with pytest.raises(ValueError):
        decide(["A"], {"A": 10.0}, {"X": 2}, cash=0, top_n=1, sell_rank=2, pct=0, fixed=0)


def test_decide_skips_unaffordable_and_never_overspends():
    ranked = ["BIG", "A", "B"]
    price = {"BIG": 400.0, "A": 30.0, "B": 45.0}
    plan = decide(ranked, price, {}, cash=200, top_n=2, sell_rank=4, pct=0.001, fixed=1.0)
    assert "BIG" not in plan.buys and set(plan.buys) == {"A", "B"}
    assert plan.cash_after >= 0


@pytest.mark.skipif(not MASTER.exists(), reason="needs data/master/dax40_cur.parquet")
def test_replay_matches_simulator():
    from research.data import load_master
    from research.signals import Panels, SignalEngine
    from research.sim import PortConfig, simulate

    P = Panels(load_master("dax40_cur"), benchmark="^GDAXI", rfr=0.025)
    cfg = signal_config({"top_n": 4, "sell_rank": 12})
    tl = SignalEngine(P, cfg).timeline(start_row=0, max_len=35)
    s = int(P.index.searchsorted(np.datetime64("2016-01-01")))
    e = len(P.index) - 1
    pc = PortConfig(top_n=4, buffer=8, weighting="drift", fees=0.001, fill="next_open",
                    on_empty="cash", capital=500, whole_shares=True, fee_fixed=1.0)
    ref = simulate(P, tl, s, e, pc, rfr=0.025, return_nav=True)["nav"]

    cash, hold = 500.0, {}
    for R in sorted(r for r in tl if s <= r and r + 1 <= e):
        f = R + 1
        px = P.O[f].copy()
        bad = ~np.isfinite(px) | (px <= 0)
        px[bad] = P.Cff[f][bad]
        price = {t: px[i] for i, t in enumerate(P.tickers) if np.isfinite(px[i]) and px[i] > 0}
        for t in hold:
            price.setdefault(t, P.Cff[f - 1, P.tickers.index(t)])
        ranked = [P.tickers[i] for i in tl[R]]
        if not ranked:
            plan = decide([], price, hold, cash, 4, 12, 0.001, 1.0)
        else:
            plan = decide(ranked, price, hold, cash, 4, 12, 0.001, 1.0)
        for t in plan.sells:
            hold.pop(t)
        for t, q in plan.buys.items():
            hold[t] = hold.get(t, 0) + q
        cash = plan.cash_after
    final = cash + sum(q * P.Cff[e, P.tickers.index(t)] for t, q in hold.items())
    assert final == pytest.approx(ref[-1], rel=1e-9)


def test_etf_ranking_matches_research_engine():
    """Picker ranking on the ETF sleeves == research engine used in the backtest."""
    import os
    import pandas as pd
    import pytest
    path = "data/master/etf_sleeves.parquet"
    if not os.path.exists(path):
        pytest.skip("no sleeve master")
    from research.etf_rotation import engine
    from research.signals import Panels
    from weekly_picker import rank_universe
    raw = pd.read_parquet(path)
    s = {"lookback_months": [6, 12], "skip_days": 0, "score": "sharpe", "abs_filter_12m": 0.06}
    P = Panels(raw, benchmark="^BSESN", rfr=0.065)
    se = engine(P, (6, 12), 0, "sharpe", "12m")
    for d in ["2012-06-01", "2020-03-27", "2024-11-08"]:
        t = int(P.index.searchsorted(pd.Timestamp(d)))
        want = [P.tickers[i] for i in se.diversified(t, se.ranked(t), limit=10)]
        sub = raw.loc[:P.index[t]].drop(columns="^BSESN", level=1)
        got, _, _ = rank_universe(sub, [x for x in P.tickers], signal_config(s), limit=10, s=s, rfr=0.065)
        assert got == want, d
