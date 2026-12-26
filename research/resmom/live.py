"""Weekly paper trading of residual momentum, one account per market.

Run every weekend, after Friday's close:
    python -m research.resmom.live                    # Nifty 500 (default)
    python -m research.resmom.live --universe etf     # n50, n100, n500, etf, dax or all
    python -m research.resmom.live --no-refresh       # use the prices already on disk

Accounts: Rs 50,000 (Nifty 50/100/500, ETFs, whole shares) or EUR 500 (DAX, fractional shares).
Each account is re-simulated from START with the same engine as the backtest (look-ahead
tested), and only NEW days / trades are appended to its ledger: rows already written never
change. Files: output/resmom/paper/<market>/nav.csv, trades.csv, holdings.csv, orders_<date>.md
Settings: research/resmom/config.json (its _note says how each market's were chosen).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.resmom import markets as M
from research.resmom import study as S
from research.resmom.engine import Config, backtest

CONFIG = json.loads((Path(__file__).with_name("config.json")).read_text())
START = CONFIG["start"]     # first decision on the week's last trading day -> fills Mon 28 Dec
DEFAULT = CONFIG["default"]
CHOICES = list(CONFIG["markets"])
PAPER_ROOT = S.OUT / "paper"


def paper_dir(market: str) -> Path:
    return PAPER_ROOT / market


def config_for(market: str) -> Config:
    c = CONFIG["markets"][market]
    return Config(**{**M.costs(market), **{k: v for k, v in c.items() if k in Config.__dataclass_fields__}})


def refresh_all(todo):
    kinds = {}
    for m in todo:                          # Nifty 50/100/500 share one price file
        k = M.info(m)["kind"]
        kinds.setdefault("pit" if k == "pit" else m, m)
    for m in kinds.values():
        M.refresh(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default=DEFAULT, choices=CHOICES + ["all"])
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--month-end", action="store_true",
                    help="the exchange is closed for the rest of this month (see the note in the orders)")
    a = ap.parse_args()
    todo = CHOICES if a.universe == "all" else [a.universe]
    if not a.no_refresh:
        refresh_all(todo)
    for m in todo:
        run(m, True if a.month_end else None)


def calendar_notes(last: pd.Timestamp, month_end: bool | None) -> list:
    """Warn when the prices alone cannot show whether the week or the month is over."""
    notes = []
    if last.dayofweek < 4:
        notes.append(f"CHECK: the latest prices are from {last:%A %d %b}. If the exchange still trades (or traded) "
                     "later that week, these orders are not final: run again after the week's last close.")
    rest = pd.bdate_range(last + pd.Timedelta(days=1), last + pd.offsets.MonthEnd(0))
    if month_end is None and 0 < len(rest) <= 3:
        notes.append(f"CHECK: if the exchange is closed on every remaining weekday of the month "
                     f"({', '.join(f'{x:%d %b}' for x in rest)}), run again with --month-end.")
    return notes


def run(market: str, month_end: bool | None = None):
    info = M.MARKETS[market]
    cfg = config_for(market)
    out = paper_dir(market)
    out.mkdir(parents=True, exist_ok=True)
    d = M.load(market)
    close = d["close"]
    last = close.index[-1]
    notes = []
    if info["index"]:
        li = d["index"].last_valid_index()
        if li != last:
            notes.append(f"WARNING: {info['name']} index ({info['index']}) last price {li.date()} but prices "
                         f"go to {last.date()}: the market filter uses a stale value - check before trading.")
    if pd.Timestamp(START) <= last:
        notes += calendar_notes(last, month_end)
    if "_warning" in CONFIG["markets"][market]:
        notes.append("NOTE: " + CONFIG["markets"][market]["_warning"])
    if pd.Timestamp(START) > last:
        # not started: preview what it would buy from cash at the latest full close
        title = f"PREVIEW - account starts {START}; final orders after that day's close"
        cash, holdings = cfg.capital, {}
        sells, buys = (), preview_buys(d, cfg)
        nav_now = cfg.capital
    else:
        res = backtest(close, d["open"], d["elig"], cfg, start=START, score=d[f"score_{cfg.signal}"],
                       mkt_index=d["index"], industry=d["industry"], first_trade_now=True,
                       last_is_month_end=month_end)
        append_ledger(res, out)
        title = f"orders for the next open after {last.date()}"
        cash, holdings = res.cash, res.holdings
        sells, buys = res.pending
        nav_now = float(res.nav.iloc[-1])
    write_orders(market, title, d, cfg, last, cash, holdings, sells, buys, nav_now, notes)


def preview_buys(d, cfg):
    """What the strategy would buy from cash at the latest close (market filter included)."""
    r = len(d["close"].index) - 1
    idx = d["index"].reindex(d["close"].index).ffill()
    if cfg.sma and not (idx.iloc[-1] > idx.rolling(cfg.sma).mean().iloc[-1]):
        return ()
    sc = d[f"score_{cfg.signal}"].iloc[r]
    hist = d["close"].notna().sum()
    ok = d["elig"].iloc[r] & sc.notna() & (hist >= int(cfg.beta_days * 0.6)) & d["close"].iloc[r].notna()
    order = sc[ok].sort_values(ascending=False).index
    per = cfg.capital / cfg.top_n
    picks, cnt = [], {}
    for t in order:
        if len(picks) >= cfg.top_n:
            break
        px = d["close"].iloc[r][t]
        if cfg.whole and px * (1 + cfg.price_buffer) * (1 + cfg.pct) + cfg.fixed > per:
            continue
        ind = d["industry"].get(t, t)
        if cfg.max_per_industry and cnt.get(ind, 0) >= cfg.max_per_industry:
            continue
        picks.append(t)
        cnt[ind] = cnt.get(ind, 0) + 1
    return tuple(picks)


def append_ledger(res, out: Path):
    navp, trp = out / "nav.csv", out / "trades.csv"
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
    pd.Series(res.holdings, name="shares").to_csv(out / "holdings.csv")


def etf_prices(sleeves) -> dict:
    """Latest close of the ETF actually bought for each sleeve (sleeve prices of index-only
    history are rescaled, so units must be sized on the real ETF price)."""
    import yfinance as yf
    emap = M.etf_map()
    tick = sorted({emap[s] for s in sleeves})
    if not tick:
        return {}
    c = yf.download(tick, period="10d", auto_adjust=True, progress=False)["Close"]
    c = c if isinstance(c, pd.DataFrame) else c.to_frame(tick[0])
    last = c.ffill().iloc[-1]
    return {s: float(last.get(emap[s], np.nan)) for s in sleeves}


def write_orders(market, title, d, cfg, last, cash, holdings, sells, buys, nav_now, notes):
    info = M.MARKETS[market]
    cur = "Rs" if info["ccy"] == "INR" else info["ccy"]
    etf = info["kind"] == "etf"
    px = d["close"].ffill().iloc[-1].copy()
    cash_after = cash + sum(holdings.get(t, 0) * px[t] * (1 - cfg.pct) - cfg.fixed for t in sells)
    per = cash_after / len(buys) if buys else 0
    sc = d[f"score_{cfg.signal}"].iloc[-1]
    real = etf_prices(list(buys) + list(holdings)) if etf else {}

    def units(t, value):
        p = real.get(t, px[t]) if etf else px[t]
        q = (value - cfg.fixed) / (1 + cfg.pct) / (p * (1 + cfg.price_buffer))
        return (np.floor(q) if cfg.whole else round(q, 4)), p

    def name(t):
        return f"{M.etf_map()[t]} ({t})" if etf else t

    filt = (f"all cash when the {'equal-weight ETF basket' if etf else info['name']} is below its "
            f"{cfg.sma}-day average" if cfg.sma else "no market filter")
    lines = [f"# Residual momentum ({info['name']}) - {title}", "",
             f"Account value {cur} {nav_now:,.2f}; cash {cur} {cash:,.2f}. "
             f"Rules: top {cfg.top_n}, keep while rank <= {cfg.buffer} at the month turn (only when the month's last "
             f"trading day also ends the week), "
             f"sell mid-month if rank > {cfg.exit_rank}, {filt}"
             + (f", max {cfg.max_per_industry} per industry." if cfg.max_per_industry else "."), ""]
    for n in notes:
        lines += [f"**{n}**", ""]
    lines += [f"| order | {'ETF (sleeve)' if etf else 'stock'} | {'units' if etf else 'shares'} "
              f"| ~price | ~value | industry |", "|---|---|---:|---:|---:|---|"]
    for t in sells:
        if etf:
            lines.append(f"| SELL | {name(t)} | all | {real.get(t, np.nan):,.2f} | "
                         f"{holdings.get(t, 0) * px[t]:,.0f} | |")
        else:
            q = holdings.get(t, 0)
            lines.append(f"| SELL | {t} | {q:g} | {px[t]:,.2f} | {q * px[t]:,.0f} | {d['industry'].get(t, '')} |")
    after = {t: f"{q:g}" if not etf else "held" for t, q in holdings.items() if t not in sells}
    for t in buys:
        q, p = units(t, per)
        after[t] = f"{q:g}"
        lines.append(f"| BUY | {name(t)} | {q:g} | {p:,.2f} | {q * p:,.2f} | {d['industry'].get(t, '')} |")
    if not sells and not buys:
        lines.append("| - | no trades this week | | | | |")
    lines += ["", "Holdings after these orders:", ""]
    for t, q in sorted(after.items()):
        lines.append(f"- {name(t)}: {q} (score {sc.get(t, np.nan):.2f})")
    md = "\n".join(lines) + "\n"
    (paper_dir(market) / f"orders_{last:%Y%m%d}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
