"""Build the one-file viewer from the saved results.

    python -m research.arena.view        # -> output/arena/arena.html (double-click to open)
"""
import json

import numpy as np
import pandas as pd

from research.arena.market import CORE, SCENARIOS
from research.arena.tournament import OUT

NAMES = {"calm_mix": "Calm mix (chosen)", "current_stocks": "Current stock strategy", "thirds": "Nifty + gold + Nasdaq thirds",
         "nifty": "Nifty 50, just hold", "lowest_risk_mix": "Lowest-risk mix", "plain_momentum": "Plain momentum", "ma_cross": "Moving-average trend",
         "breakout": "Breakout buyer", "dip_buyer": "Dip buyer", "low_volatility": "Calm stocks", "random_picker": "Random picker", "gold": "Gold, just hold"}
SHORT = {**NAMES, "calm_mix": "Calm mix", "current_stocks": "Current", "thirds": "Thirds", "nifty": "Nifty 50", "lowest_risk_mix": "Lowest risk",
         "plain_momentum": "Momentum", "ma_cross": "MA trend", "breakout": "Breakout", "random_picker": "Random", "gold": "Gold"}
IDEAS = {"high52|nofilter": "Buy near 52-week highs", "breakout|filter": "Buy 55-day breakouts", "reversal1w_uptrend|filter": "Buy one-week dips in rising stocks",
         "reversal1m|filter": "Buy last month's losers", "season|filter": "Same-month seasonality", "volume_surge|filter": "Volume surges",
         "mom12|filter": "Plain 12-month momentum", "lowvol|filter": "Calmest stocks", "residual|filter": "Residual momentum (current idea)", "res_sortino|filter": "Residual Sortino score"}
p = lambda x, d=0: f"{'−' if round(x * 100, d) < 0 else ''}{abs(x) * 100:.{d}f}%"


def main():
    ag = list(NAMES)
    h = pd.read_parquet(OUT / "history_navs.parquet")[ag].iloc[::5]
    z = np.load(OUT / "market_view.npz")
    pos = [list(z["agents"]).index(a) for a in ag]
    worlds = {"real": dict(name="Real prices, 2007-2026", dates=[f"{d:%d %b %Y}" for d in h.index], runs=[h.round().astype(int).T.to_numpy().tolist()])}
    for k, n in SCENARIOS.items():
        worlds[k] = dict(name="Artificial: " + n.lower(), per=25, runs=[z[f"{k}_{s}"][pos][:, ::2].round().astype(int).tolist() for s in range(4)])
    f = pd.read_csv(OUT / "finalists.csv")
    m = f.groupby(["name", "period"]).median(numeric_only=True)
    o = pd.read_csv(OUT / "odds_members.csv", index_col=[0, 1]).loc["2007-26"]
    lab = {"calm_mix": "Calm mix: 70% stocks, 30% Nifty/gold/Nasdaq, risk controls", "lowest_risk_mix": "Lowest-risk mix (steadier stocks)",
           "mix_25_cash": "Same mix, no risk controls, always 25% cash", "same_mix_no_vol_control": "Same mix, no risk controls, fully invested", "current_stocks": "Current stock strategy, exact live settings", "similar_stocks": "Current idea, middle of 24 similar settings", "thirds": "Nifty + gold + Nasdaq thirds", "nifty": "Nifty 50, just hold"}
    t1 = [["", "2007-20 a year", "Worst fall", "2021-26 a year", "Worst fall", "Worst 12 months", "Years-long holds of 12 months that lost", "Odds of a 20% fall in 5 years", "Trades a year"],
          [[n, p(m.loc[(k, "dev"), "cagr"], 1), p(m.loc[(k, "dev"), "maxdd"]), p(m.loc[(k, "later"), "cagr"], 1), p(m.loc[(k, "later"), "maxdd"]),
            p(m.loc[(k, "all"), "worst12m"]), p(m.loc[(k, "all"), "lose12m"]), p(o.loc[k, "fall_20"]), f"{m.loc[(k, 'all'), 'trades_yr']:.0f}"] for k, n in lab.items()]]
    t1[0][6] = "12-month holds that lost money"
    y = pd.read_csv(OUT / "years.csv", index_col=0)
    yk = ["calm_mix", "current_stocks", "thirds", "nifty"]
    t2 = [["Year"] + [SHORT[k] for k in yk], [[str(i)] + [p(y.at[i, k]) for k in yk] for i in y.index[::-1]]]
    s = pd.read_csv(OUT / "market.csv").groupby(["agent", "kind"]).median(numeric_only=True)
    t3 = [["Agent"] + list(SCENARIOS.values()), [[NAMES[a]] + [f"{p(s.loc[(a, k), 'cagr'])}<br><small class='mute'>{p(s.loc[(a, k), 'maxdd'])}</small>" for k in SCENARIOS] for a in ag]]
    F = pd.read_csv(OUT / "market_facts.csv", index_col=0)
    r, q = F.loc["normal"], F.loc["REAL Nifty 500"]
    t4 = [["Measured fact", "Artificial (normal)", "Real Nifty 500, since 2013"],
          [["Market swings in a year", p(r.market_vol), p(q.market_vol)], ["Typical stock's swings in a year", p(r.stock_vol), p(q.stock_vol)],
           ["How much stocks move together (0 to 1)", f"{r.correlation:.2f}", f"{q.correlation:.2f}"], ["Extreme stock days (3 = few)", f"{r.fat_tails:.1f}", f"{q.fat_tails:.1f}"],
           ["Extreme market days (3 = few)", f"{r.market_fat_tails:.1f}", f"{q.market_fat_tails:.1f}"], ["Wild days cluster together (0 = no)", f"{r.vol_clustering:.2f}", f"{q.vol_clustering:.2f}"],
           ["Extra yearly return of past winners", p(r.momentum_edge_yr), p(q.momentum_edge_yr)], ["Yearly bounce after a bad week, before costs", p(r.week_reversal_edge_yr), p(q.week_reversal_edge_yr)]]]
    g = pd.read_csv(OUT / "singles_families.csv", index_col=0)
    t5 = [["Idea", "A year", "Worst fall", "Trades a year"], [[n, p(g.at[k, "dev_cagr"], 1), p(g.at[k, "dev_maxdd"]), f"{g.at[k, 'dev_trades_yr']:.0f}"] for k, n in IDEAS.items()]]
    c, u = m.loc[("calm_mix", "all")], m.loc[("current_stocks", "all")]
    r3 = [y.at[i, "calm_mix"] for i in (2024, 2025, 2026)]
    D = dict(agents=ag, names=NAMES, short=SHORT, worlds=worlds, t1=t1, t2=t2, t3=t3, t4=t4, t5=t5,
             head=f"A calmer mix cut the worst fall from {p(-u.maxdd)} to {p(-c.maxdd)}, but earned less",
             sub=f"It made {p(c.cagr, 1)} a year after costs and tax since 2007, against {p(u.cagr, 1)} for the current stock strategy. Nothing tested beat the current strategy on return. "
                 f"Its last three years were weak: {p(r3[0])}, {p(r3[1])} and {p(r3[2])}.",
             note="The lines show one version of each agent (15 stocks, 100-day market filter, first trading week), so they differ a little from the table, which uses the middle of 24 versions. All accounts pay costs and tax.",
             ynote="Middle of 24 versions. 2026 runs to 17 December.",
             limits=["This is a test on past prices. It does not promise future returns, and the calm mix has never been traded live.",
                     f"I ran about 10,400 strategy versions. Choosing among that many always flatters the winner. The choice used 2007-2020 only, but the 2021-2026 prices had already been seen in earlier work, so they are a check and not a clean test.",
                     "About a quarter of the companies in the early Nifty 500 lists have no price data, mostly because they failed or merged. This flatters all stock strategies, most of all before 2013.",
                     "The Nasdaq part uses the index in rupees, less 0.5% a year. The real ETF (MON100) has at times cost about 25% more than it was worth. Without Nasdaq, the calm mix did about as well.",
                     "Tax assumes a 30% income-tax slab for gold, foreign ETFs and interest. Idle cash is assumed to earn 6% before tax, and the calm mix holds a lot of cash.",
                     f"Copying hurts. In the artificial market where everyone copies momentum, the calm mix made {p(s.loc[('calm_mix', 'crowded'), 'cagr'])} a year with a worst fall of {p(-s.loc[('calm_mix', 'crowded'), 'maxdd'])}.", "The account arithmetic was recalculated with separate code. Recent prices were spot-checked against NSE records and matched. The NSE tool returned no older share prices, so those rest on Yahoo data alone."])
    html = (OUT.parents[1] / "research/arena/template.html").read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(D, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/"))
    (OUT / "arena.html").write_text(html, encoding="utf-8")
    print(D["head"], "|", D["sub"], round(len(html) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
