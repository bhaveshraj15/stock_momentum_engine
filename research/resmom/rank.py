"""This week's residual momentum ranking, without any portfolio or orders.

    python -m research.resmom.rank                    # Nifty 500 (default)
    python -m research.resmom.rank --universe etf     # n50, n100, n500, etf, dax or all
    python -m research.resmom.rank --no-refresh       # use the prices already on disk

Writes output/resmom/ranking/<market>/ranking_<date>.md: every eligible member ranked by score
(down to the sell-rank of the frozen settings), plus whether the market filter says invest.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from research.resmom import markets as M
from research.resmom import study as S
from research.resmom.live import CHOICES, CONFIG, DEFAULT, config_for, etf_prices, refresh_all

OUT = S.OUT / "ranking"


def ranking(market: str) -> tuple[pd.DataFrame, dict]:
    """Ranked table and market-filter status at the latest full close."""
    cfg = config_for(market)
    d = M.load(market)
    close = d["close"]
    r = len(close.index) - 1
    sc = d["score_residual"].iloc[r]
    hist = close.notna().sum()
    ok = d["elig"].iloc[r] & sc.notna() & (hist >= int(cfg.beta_days * 0.6)) & close.iloc[r].notna()
    s = sc[ok].sort_values(ascending=False)
    px = close.iloc[r]
    ret = close.iloc[r] / close.iloc[max(r - 252, 0)] - 1
    emap = M.etf_map() if M.MARKETS[market]["kind"] == "etf" else {}
    df = pd.DataFrame({
        "rank": np.arange(1, len(s) + 1),
        "name": [f"{emap[t]} ({t})" if emap else t for t in s.index],
        "score": s.values,
        "1y return": ret[s.index].values,
        "price": px[s.index].values,
        "industry": [d["industry"].get(t, "") for t in s.index],
        "ticker": list(s.index),
    })
    idx = d["index"].reindex(close.index).ffill()
    status = {"date": close.index[-1], "sma": cfg.sma}
    if cfg.sma:
        avg = idx.rolling(cfg.sma).mean().iloc[-1]
        status.update(level=float(idx.iloc[-1]), avg=float(avg), invest=bool(idx.iloc[-1] > avg))
    return df, status


def write(market: str) -> str:
    info, c = M.MARKETS[market], CONFIG["markets"][market]
    df, st = ranking(market)
    show = df.head(max(c["exit_rank"], c["top_n"])).copy()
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
    lines = [f"# Residual momentum ranking ({info['name']}) - close of {st['date'].date()}", "", filt, "",
             f"How the backtest used it: hold the top {c['top_n']}"
             + (f" (at most {c['max_per_industry']} per industry)" if c["max_per_industry"] else "")
             + f"; at the month turn keep a holding while it ranks <= {c['buffer']}; sell any week it "
               f"ranks > {c['exit_rank']} or leaves the index.", ""]
    if "_warning" in c:
        lines += [f"**NOTE: {c['_warning']}**", ""]
    lines += ["| rank | " + ("ETF (sleeve)" if etf else "stock") + " | score | 1y return | price | industry |",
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
