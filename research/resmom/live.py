"""Weekly paper trading of residual momentum on the Nifty 500 (virtual Rs 50,000).

Run every weekend, after Friday's close:
    python -m research.resmom.live              # refresh prices, update ledger, write Monday's orders
    python -m research.resmom.live --no-refresh

The account is re-simulated from START with the same engine as the backtest (look-ahead
tested), and only NEW days / trades are appended to the ledger: rows already written never
change. Files: output/resmom/paper/nav.csv, trades.csv, orders_<date>.md, holdings.csv
Settings: research/resmom/config.json (frozen; chosen on 2007-2020 only, see study.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.resmom import study as S
from research.resmom.engine import Config, backtest

CONFIG = json.loads((Path(__file__).with_name("config.json")).read_text())
START = CONFIG["start"]     # first decision on the week's last trading day -> fills Mon 28 Dec
UNIVERSE = CONFIG["universe"]
PAPER = S.OUT / "paper"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-refresh", action="store_true")
    a = ap.parse_args()
    if not a.no_refresh:
        from research.resmom.data import build
        build()
    PAPER.mkdir(parents=True, exist_ok=True)
    cfg_d = {k: v for k, v in CONFIG.items() if k in Config.__dataclass_fields__}
    cfg = Config(**cfg_d)
    d = S.load(UNIVERSE)
    close = d["close"]
    last = close.index[-1]
    li = d["index"].last_valid_index()
    if li != last:
        print(f"WARNING: Nifty 500 index (^CRSLDX) last price {li.date()} but stocks go to {last.date()}: "
              "the market filter is using a stale value - check Yahoo before trading.")
    if pd.Timestamp(START) > last:
        # not started: preview what it would buy from cash at the latest full close
        title = f"PREVIEW - account starts {START}; final orders after that day's close"
        res_cash, holdings = cfg.capital, {}
        sells, buys = (), preview_buys(d, cfg)
        nav_now = cfg.capital
    else:
        res = backtest(close, d["open"], d["elig"], cfg, start=START, score=d["score_residual"],
                       mkt_index=d["index"], industry=d["industry"], first_trade_now=True)
        append_ledger(res)
        title = f"orders for the next open after {last.date()}"
        res_cash, holdings = res.cash, res.holdings
        sells, buys = res.pending
        nav_now = float(res.nav.iloc[-1])
    write_orders(title, d, cfg, last, res_cash, holdings, sells, buys, nav_now)


def preview_buys(d, cfg):
    """What the strategy would buy from cash at the latest close (market filter included)."""
    r = len(d["close"].index) - 1
    idx = d["index"].reindex(d["close"].index).ffill()
    if cfg.sma and not (idx.iloc[-1] > idx.rolling(cfg.sma).mean().iloc[-1]):
        return ()
    sc = d["score_residual"].iloc[r]
    hist = d["close"].notna().sum()
    ok = d["elig"].iloc[r] & sc.notna() & (hist >= int(cfg.beta_days * 0.6)) & d["close"].iloc[r].notna()
    order = sc[ok].sort_values(ascending=False).index
    per = cfg.capital / cfg.top_n
    picks, cnt = [], {}
    for t in order:
        if len(picks) >= cfg.top_n:
            break
        px = d["close"].iloc[r][t]
        if px * (1 + cfg.price_buffer) * (1 + cfg.pct) + cfg.fixed > per:
            continue
        ind = d["industry"].get(t, t)
        if cfg.max_per_industry and cnt.get(ind, 0) >= cfg.max_per_industry:
            continue
        picks.append(t)
        cnt[ind] = cnt.get(ind, 0) + 1
    return tuple(picks)


def append_ledger(res):
    navp, trp = PAPER / "nav.csv", PAPER / "trades.csv"
    if trp.exists():
        # the account is re-simulated each week on freshly adjusted prices; the past must not change
        o = pd.read_csv(trp, parse_dates=["date"])
        if len(o):
            new = res.trades[res.trades.date <= o.date.max()]
            a = o.groupby(["date", "asset"]).qty.sum().round(6)
            b = new.groupby(["date", "asset"]).qty.sum().round(6)
            if not a.sort_index().equals(b.sort_index()):
                diff = pd.concat({"ledger": a, "resimulated": b}, axis=1).fillna(0)
                diff = diff[diff.ledger != diff.resimulated]
                print("WARNING: re-simulated past trades differ from the ledger (price re-adjustment by "
                      "Yahoo?). The ledger is kept; check these before trading:\n" + diff.to_string())
    nav = res.nav
    if navp.exists():
        old = pd.read_csv(navp, index_col=0, parse_dates=True)["nav"]
        new = nav[nav.index > old.index[-1]]
        if len(new):
            old = pd.concat([old, old.iloc[-1] * new / nav.loc[:old.index[-1]].iloc[-1]])
        nav = old
    nav.rename("nav").to_csv(navp)
    tr = res.trades
    if trp.exists():
        o = pd.read_csv(trp, parse_dates=["date"])
        tr = pd.concat([o, tr[tr.date > o.date.max()]]) if len(o) else tr
    tr.to_csv(trp, index=False)
    pd.Series(res.holdings, name="shares").to_csv(PAPER / "holdings.csv")


def write_orders(title, d, cfg, last, cash, holdings, sells, buys, nav_now):
    px = d["close"].ffill().iloc[-1]
    cash_after = cash + sum(holdings.get(t, 0) * px[t] * (1 - cfg.pct) - cfg.fixed for t in sells)
    per = cash_after / len(buys) if buys else 0
    sc = d["score_residual"].iloc[-1]
    lines = [f"# Residual momentum (Nifty 500) - {title}", "",
             f"Account value Rs {nav_now:,.0f}; cash Rs {cash:,.0f}. "
             f"Rules: top {cfg.top_n}, keep while rank <= {cfg.buffer} at the month turn, "
             f"sell mid-month if rank > {cfg.exit_rank}, all cash when the Nifty 500 is below its "
             f"{cfg.sma}-day average, max {cfg.max_per_industry} per industry.", "",
             "| order | stock | shares | ~price | ~value | industry |", "|---|---|---:|---:|---:|---|"]
    for t in sells:
        q = holdings.get(t, 0)
        lines.append(f"| SELL | {t} | {q:g} | {px[t]:,.1f} | {q * px[t]:,.0f} | {d['industry'].get(t, '')} |")
    for t in buys:
        q = np.floor((per - cfg.fixed) / (1 + cfg.pct) / (px[t] * (1 + cfg.price_buffer)))
        lines.append(f"| BUY | {t} | {q:g} | {px[t]:,.1f} | {q * px[t]:,.0f} | {d['industry'].get(t, '')} |")
    if not sells and not buys:
        lines.append("| - | no trades this week | | | | |")
    lines += ["", "Holdings after these orders:", ""]
    after = {t: q for t, q in holdings.items() if t not in sells}
    for t in buys:
        after[t] = after.get(t, 0) + np.floor((per - cfg.fixed) / (1 + cfg.pct) / (px[t] * (1 + cfg.price_buffer)))
    for t, q in sorted(after.items()):
        lines.append(f"- {t}: {q:g} shares (score {sc.get(t, np.nan):.2f})")
    md = "\n".join(lines) + "\n"
    (PAPER / f"orders_{last:%Y%m%d}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
