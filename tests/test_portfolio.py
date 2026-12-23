"""Arithmetic tests for backtest.portfolio.Portfolio (default behaviour only)."""

import math

import pytest

from backtest.portfolio import Portfolio

D0 = "2024-01-02"
D1 = "2024-01-10"
D2 = "2024-02-01"


# ── construction ─────────────────────────────────────────────────────

def test_initial_state():
    p = Portfolio(100_000)
    assert p.cash == 100_000
    assert p.nav == 100_000
    assert p.invested_value == 0
    assert p.realized_pnl == 0
    assert p.total_return_pct == 0


@pytest.mark.parametrize("cash", [0, -1])
def test_initial_cash_must_be_positive(cash):
    with pytest.raises(ValueError):
        Portfolio(cash)


# ── buy ──────────────────────────────────────────────────────────────

def test_buy_no_fees_debits_cash():
    p = Portfolio(10_000)
    p.buy("A", 10, 100.0, D0)
    assert p.cash == pytest.approx(9_000)
    assert p.invested_value == pytest.approx(1_000)
    assert p.nav == pytest.approx(10_000)
    tx = p.transactions_df.iloc[-1]
    assert tx["action"] == "BUY" and tx["fees"] == 0


def test_buy_with_fees_pct_debits_fee():
    p = Portfolio(10_000, fees_pct=0.01)
    p.buy("A", 10, 100.0, D0)
    assert p.cash == pytest.approx(10_000 - 1_000 - 10)
    assert p.transactions_df.iloc[-1]["fees"] == pytest.approx(10)
    # avg_cost excludes fees
    assert p.holdings_df.loc["A", "avg_cost"] == pytest.approx(100)


def test_buy_explicit_fee_overrides_pct():
    p = Portfolio(10_000, fees_pct=0.01)
    p.buy("A", 10, 100.0, D0, fees=3.0)
    assert p.cash == pytest.approx(10_000 - 1_003)


def test_addon_buy_weighted_avg_cost():
    p = Portfolio(10_000)
    p.buy("A", 10, 100.0, D0)
    p.buy("A", 30, 120.0, D1)
    h = p.holdings_df.loc["A"]
    assert h["qty"] == 40
    assert h["avg_cost"] == pytest.approx((10 * 100 + 30 * 120) / 40)
    assert h["last_price"] == pytest.approx(120)
    assert h["open_date"] == D0
    assert p.cash == pytest.approx(10_000 - 1_000 - 3_600)


def test_buy_insufficient_cash_raises_and_leaves_state():
    p = Portfolio(1_000)
    with pytest.raises(ValueError):
        p.buy("A", 11, 100.0, D0)
    assert p.cash == 1_000
    assert p.holdings_df.empty


def test_buy_exact_cash_allowed():
    p = Portfolio(1_000)
    p.buy("A", 10, 100.0, D0)
    assert p.cash == pytest.approx(0)


@pytest.mark.parametrize("qty,price", [(0, 10.0), (-1, 10.0), (1, 0.0), (1, -5.0)])
def test_buy_rejects_bad_inputs(qty, price):
    p = Portfolio(1_000)
    with pytest.raises(ValueError):
        p.buy("A", qty, price, D0)


# ── sell ─────────────────────────────────────────────────────────────

def test_partial_sell_realized_pnl_no_fees():
    p = Portfolio(10_000)
    p.buy("A", 10, 100.0, D0)
    p.sell("A", 4, 150.0, D1)
    assert p.cash == pytest.approx(9_000 + 600)
    assert p.realized_pnl == pytest.approx(4 * 50)
    h = p.holdings_df.loc["A"]
    assert h["qty"] == 6
    assert h["avg_cost"] == pytest.approx(100)  # unchanged by sells
    assert p.closed_positions_df.empty


def test_sell_with_fees_reduces_proceeds_and_pnl():
    p = Portfolio(10_000, fees_pct=0.01)
    p.buy("A", 10, 100.0, D0)          # fee 10
    p.sell("A", 10, 150.0, D1)         # fee 15
    assert p.cash == pytest.approx(10_000 - 1_010 + 1_500 - 15)
    # realized P&L includes only the sell-side fee
    assert p.realized_pnl == pytest.approx(500 - 15)
    tx = p.transactions_df.iloc[-1]
    assert tx["proceeds"] == pytest.approx(1_485)
    assert tx["realized_pnl_pct"] == pytest.approx(50)


def test_full_exit_creates_closed_position():
    p = Portfolio(10_000)
    p.buy("A", 10, 100.0, D0)
    p.sell("A", 10, 80.0, D1)
    assert p.holdings_df.empty
    cp = p.closed_positions_df
    assert len(cp) == 1
    row = cp.iloc[0]
    assert row["ticker"] == "A"
    assert row["qty"] == 10
    assert row["avg_buy_price"] == pytest.approx(100)
    assert row["sell_price"] == pytest.approx(80)
    assert row["cost_basis"] == pytest.approx(1_000)
    assert row["proceeds"] == pytest.approx(800)
    assert row["realized_pnl"] == pytest.approx(-200)
    assert row["realized_pnl_pct"] == pytest.approx(-20)
    assert row["holding_days"] == 8
    assert p.nav == pytest.approx(9_800)


def test_realized_pnl_accumulates_over_round_trips():
    p = Portfolio(10_000)
    p.buy("A", 10, 100.0, D0)
    p.sell("A", 10, 110.0, D1)
    p.buy("B", 5, 200.0, D1)
    p.sell("B", 5, 190.0, D2)
    assert p.realized_pnl == pytest.approx(100 - 50)
    assert p.nav == pytest.approx(10_050)
    assert len(p.closed_positions_df) == 2


def test_sell_errors():
    p = Portfolio(10_000)
    with pytest.raises(ValueError):
        p.sell("A", 1, 100.0, D0)       # not held
    p.buy("A", 10, 100.0, D0)
    with pytest.raises(ValueError):
        p.sell("A", 11, 100.0, D1)      # oversell
    with pytest.raises(ValueError):
        p.sell("A", 0, 100.0, D1)
    with pytest.raises(ValueError):
        p.sell("A", 1, 0.0, D1)


# ── update_prices / NAV ──────────────────────────────────────────────

def test_nav_is_cash_plus_market_value():
    p = Portfolio(10_000)
    p.buy("A", 10, 100.0, D0)
    p.buy("B", 20, 50.0, D0)
    p.update_prices({"A": 130.0, "B": 40.0}, D1)
    assert p.invested_value == pytest.approx(10 * 130 + 20 * 40)
    assert p.nav == pytest.approx(p.cash + 1_300 + 800)
    assert p.unrealized_pnl == pytest.approx(300 - 200)
    assert p.total_pnl == pytest.approx(100)
    assert p.total_return_pct == pytest.approx(1.0)


@pytest.mark.parametrize("bad", [float("nan"), 0.0, None, -5.0])
def test_update_prices_ignores_nan_zero_none_negative(bad):
    p = Portfolio(10_000)
    p.buy("A", 10, 100.0, D0)
    p.update_prices({"A": 120.0}, D1)
    p.update_prices({"A": bad}, D2)
    assert p.holdings_df.loc["A", "last_price"] == pytest.approx(120)
    assert p.nav == pytest.approx(9_000 + 1_200)


def test_update_prices_missing_ticker_keeps_last_price():
    p = Portfolio(10_000)
    p.buy("A", 10, 100.0, D0)
    p.update_prices({}, D1)
    assert p.nav == pytest.approx(10_000)


def test_update_prices_records_nav_history():
    p = Portfolio(10_000)
    p.buy("A", 10, 100.0, D0)
    p.update_prices({"A": 100.0}, D0)
    p.update_prices({"A": 110.0}, D1)
    hist = p.nav_history_df
    assert list(hist.index) == [D0, D1]
    assert hist.loc[D1, "nav"] == pytest.approx(10_100)
    assert hist.loc[D1, "cash"] == pytest.approx(9_000)
    assert hist.loc[D1, "invested"] == pytest.approx(1_100)
    assert hist.loc[D1, "n_positions"] == 1
    assert hist.loc[D1, "daily_return_pct"] == pytest.approx(1.0)
    assert math.isnan(hist.loc[D0, "daily_return_pct"])


# ── rebalance_to ─────────────────────────────────────────────────────

def test_rebalance_from_cash_splits_equally():
    p = Portfolio(10_000)
    ev = p.rebalance_to(["A", "B"], {"A": 100.0, "B": 300.0}, D0)
    h = p.holdings_df
    assert h.loc["A", "qty"] == 50          # 5000 / 100
    assert h.loc["B", "qty"] == 16          # int(5000 / 300)
    assert p.cash == pytest.approx(10_000 - 5_000 - 4_800)
    assert ev["n_new"] == 2
    assert ev["sold"] == [] and ev["held"] == []
    assert {b["ticker"] for b in ev["bought"]} == {"A", "B"}
    assert ev["cash_available"] == pytest.approx(10_000)


def test_rebalance_sells_exits_leaves_held_untouched_and_buys_new():
    p = Portfolio(10_000)
    p.rebalance_to(["A", "B"], {"A": 100.0, "B": 100.0}, D0)   # 50 each, cash 0
    assert p.cash == pytest.approx(0)

    ev = p.rebalance_to(["B", "C", "D"], {"A": 120.0, "B": 200.0, "C": 50.0, "D": 40.0}, D1)

    # A sold at 120
    assert [s["ticker"] for s in ev["sold"]] == ["A"]
    assert ev["sold"][0]["pnl"] == pytest.approx(50 * 20)
    assert ev["cash_from_sells"] == pytest.approx(6_000)
    assert ev["sell_pnl"] == pytest.approx(1_000)
    # B held, qty untouched (not resized despite doubling)
    assert ev["held"] == ["B"]
    h = p.holdings_df
    assert h.loc["B", "qty"] == 50
    assert h.loc["B", "avg_cost"] == pytest.approx(100)
    assert h.loc["B", "last_price"] == pytest.approx(200)   # marked to market
    # 6000 split equally between C and D
    assert ev["n_new"] == 2
    assert h.loc["C", "qty"] == 60      # 3000 / 50
    assert h.loc["D", "qty"] == 75      # 3000 / 40
    assert p.cash == pytest.approx(0)
    assert "A" not in h.index
    assert len(p.closed_positions_df) == 1
    assert p.nav == pytest.approx(50 * 200 + 60 * 50 + 75 * 40)


def test_rebalance_uses_all_cash_not_only_sell_proceeds():
    p = Portfolio(10_000)
    p.buy("A", 10, 100.0, D0)                 # cash 9000
    p.rebalance_to(["B"], {"A": 100.0, "B": 10.0}, D1)
    assert p.holdings_df.loc["B", "qty"] == 1_000
    assert p.cash == pytest.approx(0)


def test_rebalance_skips_unaffordable_names():
    p = Portfolio(1_000)
    ev = p.rebalance_to(["CHEAP", "PRICEY"], {"CHEAP": 10.0, "PRICEY": 600.0}, D0)
    # 500 per name: PRICEY can't afford a single share and is skipped;
    # its share of cash stays uninvested.
    assert [b["ticker"] for b in ev["bought"]] == ["CHEAP"]
    assert p.holdings_df.loc["CHEAP", "qty"] == 50
    assert "PRICEY" not in p.holdings_df.index
    assert p.cash == pytest.approx(500)
    assert ev["n_new"] == 2


def test_rebalance_drops_targets_without_valid_price():
    p = Portfolio(1_000)
    ev = p.rebalance_to(["A", "B", "C"], {"A": 10.0, "B": float("nan"), "C": 0.0}, D0)
    # only A has a valid price -> it gets all the cash
    assert ev["n_new"] == 1
    assert p.holdings_df.loc["A", "qty"] == 100
    assert list(p.holdings_df.index) == ["A"]


def test_rebalance_no_valid_prices_is_noop():
    p = Portfolio(10_000)
    p.buy("A", 10, 100.0, D0)
    ev = p.rebalance_to(["X", "Y"], {"X": float("nan"), "A": 150.0}, D1)
    assert ev == {"sold": [], "bought": [], "held": [],
                  "cash_from_sells": 0.0, "sell_pnl": 0.0,
                  "cash_available": 9_000, "n_new": 0}
    # held position not sold, not even marked
    assert p.holdings_df.loc["A", "qty"] == 10
    assert p.holdings_df.loc["A", "last_price"] == pytest.approx(100)
    assert len(p.transactions_df) == 1


def test_rebalance_empty_target_is_noop():
    p = Portfolio(10_000)
    p.buy("A", 10, 100.0, D0)
    ev = p.rebalance_to([], {"A": 150.0}, D1)
    assert ev["n_new"] == 0 and ev["sold"] == []
    assert p.holdings_df.loc["A", "qty"] == 10


def test_rebalance_same_targets_holds_everything():
    p = Portfolio(10_000)
    p.rebalance_to(["A", "B"], {"A": 100.0, "B": 100.0}, D0)
    n_tx = len(p.transactions_df)
    ev = p.rebalance_to(["A", "B"], {"A": 90.0, "B": 130.0}, D1)
    assert ev["held"] == ["A", "B"]
    assert ev["sold"] == [] and ev["bought"] == []
    assert len(p.transactions_df) == n_tx
    assert p.nav == pytest.approx(50 * 90 + 50 * 130)


def test_rebalance_with_fees_does_not_overspend():
    # Regression: rebalance_to used to size qty as int(cash/price), ignoring
    # fees_pct, so buy() raised "Insufficient cash" whenever fees_pct > 0.
    p = Portfolio(1_000, fees_pct=0.01)
    p.rebalance_to(["A"], {"A": 100.0}, D0)
    assert p.cash >= 0
    assert p.holdings_df.loc["A", "qty"] == 9
