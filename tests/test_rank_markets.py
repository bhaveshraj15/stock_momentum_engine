"""Member lists of the ranking-only markets."""
import pytest

from research.resmom import markets as M

SIZE = {"mdax": 50, "eurostoxx50": 50, "sp500": 503, "nasdaq100": 101, "nikkei225": 225}


@pytest.mark.parametrize("market", list(M.RANK_ONLY))
def test_member_list(market):
    u = M.member_list(market)
    t = u["tickers"]
    assert len(t) == len(set(t)) == SIZE[market]
    assert all(isinstance(x, str) for x in t)
    assert set(u["names"]) == set(t)
    assert set(u.get("industry", {})) <= set(t)
