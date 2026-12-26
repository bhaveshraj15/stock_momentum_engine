# Strategy arena

Tests many strategies on one Rs 50,000 account and scores them on how much losing hurts. It also has an
artificial market where the same strategies trade against each other. Nothing here places orders or
changes the weekly ranking.

    python -m research.arena.data                  # clean prices and all scores (about 1 min)
    python -m research.arena.tournament singles    # 1,232 runs
    python -m research.arena.tournament blends     # 9,216 runs, several minutes
    python -m research.arena.tournament random     # 200 random stock pickers
    python -m research.arena.finalists             # costs, neighbours, missing assets, odds of loss
    python -m research.arena.history               # the viewer's agents on real prices
    python -m research.arena.market                # artificial market, 6 kinds x 12 runs
    python -m research.arena.independent           # the chosen mix recalculated with separate code
    python -m research.arena.view                  # output/arena/arena.html, open by double-click

**Score.** The average result over all 12-month holds, with each loss counted 2.25 times. Costs and tax are included.

**Choice rule, set before the first run.** Use 2007-2020 only. Compare families by their middle member. The middle
member's worst fall may not be deeper than 20%. The 2021-2026 prices were seen in earlier work, so they are a check, not a clean test.

**Chosen: the calm mix.**
- 70% in Nifty 500 stocks ranked by `res_sharpe`: 8 to 15 names, at most 3 per industry, in cash when the Nifty 500 is below its 100- or 200-day average.
- 30% in equal parts Nifty 50, gold and Nasdaq 100.
- Everything is scaled down when the account's own 60-day volatility is above 12% a year, and held at half size after a 10% fall until half of it is won back or 26 weeks pass.

The runner-up (`res_sortino`, no brake) scored 0.1634 against 0.1638, so treat the two as equal.

**Data fixes** (written to `data/master/lab_*`, the live files are untouched)
- Yahoo leaves some splits and demergers unadjusted. They are repaired and listed in `output/arena/corporate_actions_fixed.csv`.
- The Nasdaq ETF (MON100) has traded up to about 25% above fund value, so the Nasdaq part uses the index in rupees less 0.5% a year.
- The first Nifty 500 lists lack prices for about a quarter of their members, which flatters stock strategies before 2013.

## Experiments

`experiments/` holds the later tests that led to the live strategy (Sortino score, 5 stocks). Run them from the project
root; results go to `output/arena/`. The main ones:

    python research/arena/experiments/random_order.py       # 100 random journeys, 3 scores, 5/10/15 stocks (2 min)
    python research/arena/experiments/random_stop20.py      # the same with a 20% stop (needs random_order)
    python research/arena/experiments/random_cash_stop.py   # 25% cash, 10% stop (needs random_order)
    python research/arena/experiments/pareto.py             # return against worst fall (needs the two above, and matplotlib)
    python research/arena/experiments/paper_2025.py         # the live strategy replayed from January 2025
    python research/arena/experiments/smaller_indexes.py    # the live strategy on Nifty 50, 100 and 500

The calm mix above was not adopted for the live ranking.
