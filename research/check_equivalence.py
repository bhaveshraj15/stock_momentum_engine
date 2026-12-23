"""
Check that research/signals.py + sim.py reproduce backtest/engine.py.

Run:  python -m research.check_equivalence
"""
import logging, sys, time
import numpy as np
import pandas as pd

from research.data import load_master
from research.signals import Panels, SignalConfig, SignalEngine
from research.sim import PortConfig, simulate


def main(start="2019-01-01", end="2024-12-31", rebalance="monthly", mode="returns"):
    from backtest.engine import BacktestEngine
    logging.basicConfig(level=logging.ERROR)
    t0 = time.time()
    eng = BacktestEngine(universe="config/universes/nifty50.yaml", start=start, end=end,
                         rebalance=rebalance, mode=mode, volume_confirm=False,
                         benchmark="^NSEI", initial_cash=1e8)
    res = eng.run()
    t_prod = time.time() - t0
    raw = load_master("nifty50_cur")
    prod_t = set(res.portfolio.transactions_df["ticker"]) | {"^NSEI"}
    from data.loader import UniverseLoader
    uni = set(UniverseLoader("config/universes/nifty50.yaml").get_tickers()) | {"^NSEI"}
    raw = raw.loc[:, raw.columns.get_level_values(1).isin(uni)]
    t0 = time.time()
    P = Panels(raw, benchmark="^NSEI", rfr=0.065)
    cfg = SignalConfig(mode=mode, rebalance=rebalance, require_all_lookbacks=False)
    se = SignalEngine(P, cfg)
    s = P.index.searchsorted(pd.Timestamp(start)); e = P.index.searchsorted(pd.Timestamp(end), "right") - 1
    tl = se.timeline(start_row=s)
    tl10 = {k: v[:10] for k, v in tl.items()}
    out = simulate(P, tl10, s, e, PortConfig(top_n=10, fees=0, fill="close", on_empty="hold"), return_nav=True)
    t_fast = time.time() - t0
    log = res.rebalance_log
    n_same = n_tot = 0; diffs = []
    for d, row in log.iterrows():
        r = P.index.get_loc(d)
        mine = [P.tickers[i] for i in tl.get(r, [])[:10]]
        prod = list(row["selected"])
        n_tot += 1
        if mine == prod:
            n_same += 1
        else:
            diffs.append((d.date(), set(prod) ^ set(mine), mine == prod or set(mine) == set(prod)))
    print(f"exact-order match {n_same}/{n_tot}; set-equal {sum(1 for x in diffs if x[2]) + n_same}/{n_tot}")
    for x in diffs[:8]:
        print("  diff", x[0], sorted(x[1]))
    print(f"prod CAGR {res.metrics['cagr']:.4f} DD {res.metrics['max_drawdown']:.4f} | fast CAGR {out['cagr']:.4f} DD {out['max_dd']:.4f}")
    print(f"time prod {t_prod:.1f}s  fast {t_fast:.2f}s")


if __name__ == "__main__":
    main(*sys.argv[1:])
