"""
research/
---------
Fast, vectorised research harness for robustness testing of the momentum
strategy across many history chunks (rolling windows, walk-forward).

    data.py     build / load a "master" OHLCV parquet per universe (one download)
    signals.py  vectorised indicator panels + per-rebalance ranked candidate lists
    sim.py      portfolio simulation of a candidate timeline on any date window
    evaluate.py rolling-window + walk-forward evaluation, robust scoring

The production engine (backtest/engine.py) is untouched in behaviour; this
package is checked against it in research/check_equivalence.py.
"""
