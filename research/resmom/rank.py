"""This week's residual momentum ranking, without any portfolio or orders.

    python -m research.resmom.rank                    # Nifty 500 (default)
    python -m research.resmom.rank --universe etf     # any market below, or all
    python -m research.resmom.rank --no-refresh       # use the prices already on disk

Markets: n500 n100 n50 etf dax, and mdax eurostoxx50 sp500 nasdaq100 nikkei225 (ranking only:
today's members, settings not backtested there).

Writes output/resmom/ranking/<market>/ranking_<date>.md: every eligible member ranked by score
(down to the sell-rank of the frozen settings), plus whether the market filter says invest.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from research.resmom import markets as M
from research.resmom import study as S
from research.resmom.engine import Config
from research.resmom.live import CHOICES as TESTED
from research.resmom.live import CONFIG, DEFAULT, config_for, etf_prices, refresh_all

OUT = S.OUT / "ranking"
CHOICES = TESTED + list(M.RANK_ONLY)
RANK_ONLY_SMA, RANK_ONLY_SHOW = 100, 60     # the Nifty 500 filter, shown for information


def ranking(market: str) -> tuple[pd.DataFrame, dict]:
    """Ranked table and market-filter status at the latest full close."""
    cfg = config_for(market) if market in TESTED else Config(sma=RANK_ONLY_SMA)
    d = M.load(market)
    close = d["close"]
    r = len(close.index) - 1
    sc = d[f"score_{cfg.signal}"].iloc[r]
    hist = close.notna().sum()
    ok = d["elig"].iloc[r] & sc.notna() & (hist >= int(cfg.beta_days * 0.6)) & close.iloc[r].notna()
    s = sc[ok].sort_values(ascending=False)
    px = close.iloc[r]
    ret = close.iloc[r] / close.iloc[max(r - 252, 0)] - 1
    emap = M.etf_map() if M.info(market)["kind"] == "etf" else {}
    names = d.get("names", {})

    def label(t):
        return f"{emap[t]} ({t})" if emap else f"{t} ({names[t]})" if t in names else t

    df = pd.DataFrame({
        "rank": np.arange(1, len(s) + 1),
        "name": [label(t) for t in s.index],
        "score": s.values,
        "1y return": ret[s.index].values,
        "price": px[s.index].values,
        "industry": [d["industry"].get(t, "") for t in s.index],
        "ticker": list(s.index),
    })
    idx = d["index"].reindex(close.index).ffill()
    status = {"date": close.index[-1], "sma": cfg.sma, "index_date": d["index"].last_valid_index()}
    if cfg.sma:
        avg = idx.rolling(cfg.sma).mean().iloc[-1]
        status.update(level=float(idx.iloc[-1]), avg=float(avg), invest=bool(idx.iloc[-1] > avg))
    return df, status


def write(market: str) -> str:
    info, c = M.info(market), CONFIG["markets"].get(market)
    df, st = ranking(market)
    show = df.head(max(c["exit_rank"], c["top_n"]) if c else RANK_ONLY_SHOW).copy()
    etf = info["kind"] == "etf"
    if etf:                                 # index-only sleeves have rescaled prices: show the real ETF
        real = etf_prices(list(show["ticker"]))
        show["price"] = [real[t] for t in show["ticker"]]
    what = "the equal-weight ETF basket" if etf else info["name"]
    if st["sma"]:
        verdict = "INVEST" if st["invest"] else "STAY IN CASH"
        filt = (f"**Market filter: {verdict}** - {what} at {st['level']:,.2f} vs its {st['sma']}-day "
                f"average {st['avg']:,.2f}.")
    else:
        filt = "Market filter: none for this market (always invested)."
    use = (f"How the backtest used it: hold the top {c['top_n']}"
             + (f" (at most {c['max_per_industry']} per industry)" if c["max_per_industry"] else "")
             + f"; when the month's last trading day also ends the week, keep a holding only while it "
               f"ranks <= {c['buffer']}; sell any week it "
               f"ranks > {c['exit_rank']} or leaves the index."
             + (f" Skip a stock if one share costs more than its slot (Rs {info['capital'] / c['top_n']:,.0f} with "
                f"Rs {info['capital']:,.0f})." if info["kind"] == "pit" else "")) if c else (
        "Ranking only: this market was not backtested, so the filter (the Nifty 500 setting) and any "
        "cut-off are untested here. Members are today's list.")
    lines = [f"# {(c or {}).get('name', 'Residual momentum')} ranking ({info['name']}) - close of {st['date'].date()}", "", filt, "", use, ""]
    if c and c["signal"] == "sortino":
        lines += ["Score: (stock's Sortino ratio - beta x the market's Sortino ratio) / the stock's own volatility, "
                  "over the past year without the latest month.", ""]
    if info["index"] and st["index_date"] != st["date"]:
        lines += [f"**WARNING: last {info['name']} index price is {st['index_date'].date()}: check the filter.**", ""]
    if c and "_warning" in c:
        lines += [f"**NOTE: {c['_warning']}**", ""]
    lines += ["| rank | " + ("ETF (sleeve)" if etf else "stock") + " | score | 1y return | price (" + info["ccy"] + ") | industry |",
              "|---:|---|---:|---:|---:|---|"]
    for row in show.itertuples(index=False):
        lines.append(f"| {row.rank} | {row.name} | {row.score:.2f} | {row[3]:+.1%} | {row.price:,.2f} | "
                     f"{row.industry} |")
    lines += ["", f"{len(df)} eligible members ranked; top {len(show)} shown."]
    md = "\n".join(lines) + "\n"
    out = OUT / market
    out.mkdir(parents=True, exist_ok=True)
    (out / f"ranking_{st['date']:%Y%m%d}.md").write_text(md, encoding="utf-8")
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default=DEFAULT, choices=CHOICES + ["all"])
    ap.add_argument("--no-refresh", action="store_true")
    a = ap.parse_args()
    todo = CHOICES if a.universe == "all" else [a.universe]
    if not a.no_refresh:
        refresh_all(todo)
    for m in todo:
        print(write(m))


if __name__ == "__main__":
    main()
