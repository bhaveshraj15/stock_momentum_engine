"""
weekly_picker.py
----------------
Stateful weekly momentum picker for a small real account.

Reads a portfolio state file (config/portfolios/*.yaml: universe, strategy,
costs, cash, holdings), ranks the universe, and prints the exact orders for
this week: which holdings to sell and how many WHOLE shares of which new names
to buy.  Place them at the next session's open.

Strategy (validated in research/small_capital.py, weekly, 2013-2026):
  * score     = return over `lookback_months` ending `skip_days` ago
                (12 months ending ~1 month ago = classic 12-1 momentum)
  * no trend gate, no minimum-return gate, no volume score
  * diversify = skip a name whose 126-day return correlation with a
                better-ranked candidate exceeds 0.85
  * hold      = keep a holding while it ranks within `sell_rank`
  * buy       = fill empty slots (up to `top_n`) with the best-ranked names
                whose single share fits the cash slot; split free cash
                equally over the new names; existing holdings never resized
  * nothing ranks -> go to cash

ETF rotation (universe: etf_sleeves, validated in research/etf_rotation.py
and research/rotation_checks.py, 2006-2026): the universe is one ETF per asset
class (Indian broad/sector, gold, silver, Nasdaq, ...).  Ranking runs on long
spliced histories (research/etf_data.py: ETF prices, index proxies before the
ETF existed); orders are placed in the real ETF tickers from `etf_map`.
Strategy keys used there: lookback_months as a list (ranks summed), score:
sharpe, abs_filter_12m: 0.06 (only assets whose 12-month return beats cash).

Usage:
    python weekly_picker.py --portfolio config/portfolios/etf_50k.yaml
    python weekly_picker.py --portfolio config/portfolios/nifty_50k.yaml
    python weekly_picker.py --portfolio config/portfolios/dax_500.yaml --apply
    python weekly_picker.py --portfolio ... --asof 2025-06-06   # historical check

--apply writes the planned orders (at last close + costs) into the YAML as the
new cash/holdings.  If your real fills differ, edit the YAML afterwards.
"""
from __future__ import annotations

import argparse
import logging
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from research.data import patch_artifacts                    # noqa: E402
from research.signals import Panels, SignalConfig, SignalEngine  # noqa: E402

logger = logging.getLogger("weekly_picker")


# ---------------------------------------------------------------------------
# Order logic (pure: same rules as research/sim.py drift + whole shares)
# ---------------------------------------------------------------------------

@dataclass
class Plan:
    sells: Dict[str, float] = field(default_factory=dict)   # ticker -> shares
    keeps: List[str] = field(default_factory=list)
    buys: Dict[str, int] = field(default_factory=dict)      # ticker -> shares
    cash_after: float = 0.0
    fees: float = 0.0


def decide(ranked: List[str], price: Dict[str, float], holdings: Dict[str, float],
           cash: float, top_n: int, sell_rank: int, pct: float, fixed: float,
           price_buffer: float = 0.0) -> Plan:
    """
    ranked   : candidate tickers, best first (already diversified)
    price    : expected fill price per ticker (last close live, next open in replay)
    holdings : current shares per ticker
    Buys are sized at price * (1 + price_buffer) so a gap up does not overspend.
    """
    plan = Plan()
    cand = [t for t in ranked if price.get(t, np.nan) > 0]
    held = {t for t, q in holdings.items() if q > 0}
    keep = [t for t in cand[:sell_rank] if t in held][:top_n]
    plan.keeps = keep

    for t in sorted(held - set(keep)):
        p = price.get(t, np.nan)
        if not (p > 0):
            raise ValueError(f"no price for holding {t}: cannot value the sell")
        q = holdings[t]
        cash += q * p * (1 - pct) - fixed
        plan.fees += q * p * pct + fixed
        plan.sells[t] = q

    slots = top_n - len(keep)
    if slots > 0 and cash > 0:
        per = cash / slots
        bp = {t: price[t] * (1 + price_buffer) for t in cand}
        new = [t for t in cand if t not in keep and bp[t] * (1 + pct) + fixed <= per][:slots]
        if new:
            per = cash / len(new)
            for t in new:
                q = math.floor((per - fixed) / (1 + pct) / bp[t])
                if q <= 0:
                    continue
                cost = q * price[t]
                cash -= cost * (1 + pct) + fixed
                plan.fees += cost * pct + fixed
                plan.buys[t] = q
    plan.cash_after = cash
    return plan


# ---------------------------------------------------------------------------
# Data + ranking
# ---------------------------------------------------------------------------

def load_portfolio(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        pf = yaml.safe_load(f)
    pf["holdings"] = {str(k): float(v) for k, v in (pf.get("holdings") or {}).items() if v}
    return pf


def signal_config(s: dict) -> SignalConfig:
    lb = s.get("lookback_months", 12)
    lb = tuple(int(x) for x in lb) if isinstance(lb, (list, tuple)) else (int(lb),)
    return SignalConfig(lookbacks=lb, mode=str(s.get("score", "returns")),
                        skip_days=int(s.get("skip_days", 21)),
                        use_trend_gate=False, use_minret_gate=False,
                        volume_confirm=False, volume_weight=0.0,
                        require_all_lookbacks=True, diversify=True,
                        div_threshold=float(s.get("corr_threshold", 0.85)),
                        div_window=int(s.get("corr_window", 126)),
                        rebalance="weekly")


def fetch_prices(tickers: List[str], asof: Optional[str], days: int = 650) -> pd.DataFrame:
    from data.fetcher import Fetcher
    end = pd.Timestamp(asof) if asof else pd.Timestamp(datetime.today().date())
    start = (end - timedelta(days=days)).strftime("%Y-%m-%d")
    raw = Fetcher(cache_dir=None).fetch(tickers, start=start,
                                        end=(end + timedelta(days=1)).strftime("%Y-%m-%d"))
    raw = raw[raw.index <= end]
    return patch_artifacts(raw.astype(float))


def apply_abs_filter(se: SignalEngine, P: Panels, s: dict) -> None:
    """Absolute momentum: only names whose 12-month return beats `abs_filter_12m`."""
    h = s.get("abs_filter_12m")
    if h is not None:
        with np.errstate(invalid="ignore"):
            se.gate &= P.ret(0, 252) > float(h)


def rank_universe(raw: pd.DataFrame, universe: List[str], cfg: SignalConfig, limit: int,
                  s: Optional[dict] = None, rfr: float = 0.0):
    """Return (ranked tickers, score Series, as-of date) at the last row."""
    cols = [t for t in universe if t in raw["Close"].columns]
    sub = raw.loc[:, raw.columns.get_level_values(1).isin(cols)]
    P = Panels(sub, benchmark=None, rfr=rfr)
    se = SignalEngine(P, cfg)
    apply_abs_filter(se, P, s or {})
    t = len(P.index) - 1
    order = se.diversified(t, se.ranked(t), limit=limit)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            score = pd.Series(np.nanmean(se.mom[t], axis=1), index=P.tickers)  # mean over lookbacks
    return [P.tickers[i] for i in order], score, P.index[t]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def build_table(pf, ranked, score, last, plan: Plan) -> pd.DataFrame:
    rows = []
    rank_of = {t: i + 1 for i, t in enumerate(ranked)}
    names = list(dict.fromkeys(ranked[: pf["strategy"]["sell_rank"]] + list(pf["holdings"])))
    for t in names:
        held = pf["holdings"].get(t, 0)
        if t in plan.sells:
            act, q = "SELL", plan.sells[t]
        elif t in plan.buys:
            act, q = "BUY", plan.buys[t]
        elif t in plan.keeps:
            act, q = "HOLD", held
        else:
            act, q = "", 0
        rows.append({"rank": rank_of.get(t, np.nan), "ticker": t,
                     "score": round(float(score.get(t, np.nan)), 3),
                     "last_close": round(last.get(t, np.nan), 2),
                     "action": act, "shares": q,
                     "value": round(q * last.get(t, np.nan), 2) if q else 0.0})
    df = pd.DataFrame(rows)
    df["_o"] = df["action"].map({"SELL": 0, "BUY": 1, "HOLD": 2}).fillna(3)
    return df.sort_values(["_o", "rank"]).drop(columns="_o").reset_index(drop=True)


def strategy_text(pf) -> str:
    s = pf["strategy"]
    lb = s.get("lookback_months", 12)
    lb = "+".join(map(str, lb)) if isinstance(lb, (list, tuple)) else str(lb)
    t = f"{s.get('score', 'returns')} over {lb} months (skip {s.get('skip_days', 21)} days)"
    if s.get("abs_filter_12m") is not None:
        t += f", only if 12-month return > {float(s['abs_filter_12m']):.0%}"
    return t


def render_md(pf, table, plan, asof, cash_before, top_n, sell_rank) -> str:
    cur = pf.get("currency", "")
    held_val = sum(q * table.set_index("ticker")["last_close"].get(t, 0) for t, q in pf["holdings"].items())
    lines = [f"# Weekly picks - {pf['name']} - prices as of {asof:%Y-%m-%d}", "",
             f"Strategy: {strategy_text(pf)}, hold {top_n}, sell when rank > {sell_rank}. "
             f"Place orders at the next open.", "",
             f"Portfolio before: cash {cash_before:,.2f} {cur} + holdings {held_val:,.2f} {cur}", ""]
    acts = table[table.action.isin(["SELL", "BUY"])]
    if acts.empty:
        lines += ["**No trades this week.**", ""]
    else:
        lines += ["## Orders", "", "| action | ticker | shares | ~price | ~value |", "|---|---|---:|---:|---:|"]
        for _, r in acts.iterrows():
            lines.append(f"| {r.action} | {r.ticker} | {r.shares:g} | {r.last_close:,.2f} | {r.value:,.2f} |")
        lines += ["", f"Estimated costs {plan.fees:,.2f} {cur}; cash after {plan.cash_after:,.2f} {cur}", ""]
    lines += ["## Ranking", "", "Order = sum of ranks across the lookback windows; score shown = average of them.", "",
              "| rank | ticker | score | close | status |", "|---:|---|---:|---:|---|"]
    for _, r in table.sort_values("rank").iterrows():
        rk = "-" if pd.isna(r["rank"]) else int(r["rank"])
        lines.append(f"| {rk} | {r.ticker} | {r.score} | {r.last_close:,.2f} | {r.action} |")
    return "\n".join(lines) + "\n"


def apply_to_yaml(path: Path, pf, plan: Plan):
    h = dict(pf["holdings"])
    for t in plan.sells:
        h.pop(t, None)
    for t, q in plan.buys.items():
        h[t] = h.get(t, 0) + q
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"(?m)^cash:.*$", f"cash: {plan.cash_after:.2f}", text)
    block = "holdings:" + ("\n" + "\n".join(f"  {t}: {int(q) if float(q).is_integer() else q}"
                                            for t, q in sorted(h.items())) if h else " {}") + "\n"
    text = re.sub(r"(?ms)^holdings:.*\Z", block, text)
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--portfolio", required=True)
    ap.add_argument("--asof", default=None, help="YYYY-MM-DD: use prices up to this date")
    ap.add_argument("--output-dir", default="output/runs")
    ap.add_argument("--apply", action="store_true", help="write planned orders into the portfolio YAML")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    path = Path(a.portfolio)
    pf = load_portfolio(path)
    s, c = pf["strategy"], pf["costs"]
    top_n, sell_rank = int(s["top_n"]), int(s["sell_rank"])

    rfr = float(s.get("rfr", 0.0))
    if pf["universe"] == "etf_sleeves":
        from research.etf_data import build
        etf_map = {str(k): str(v) for k, v in pf["etf_map"].items()}
        sig = build()
        if a.asof:
            sig = sig[sig.index <= pd.Timestamp(a.asof)]
        sleeves, sc, asof = rank_universe(sig, list(etf_map), signal_config(s), limit=max(sell_rank, 35),
                                          s=s, rfr=rfr)
        ranked = [etf_map[x] for x in sleeves]
        score = pd.Series({etf_map[k]: v for k, v in sc.items() if k in etf_map})
        raw = fetch_prices(list(dict.fromkeys(list(etf_map.values()) + list(pf["holdings"]))), a.asof)
    else:
        from data.loader import UniverseLoader
        universe = UniverseLoader(ROOT / pf["universe"]).get_tickers()
        raw = fetch_prices(list(dict.fromkeys(universe + list(pf["holdings"]))), a.asof)
        ranked, score, asof = rank_universe(raw, universe, signal_config(s), limit=max(sell_rank, 35),
                                            s=s, rfr=rfr)
    last = raw["Close"].ffill().iloc[-1].to_dict()

    stale = [t for t in pf["holdings"] if not (last.get(t, np.nan) > 0)]
    if stale:
        sys.exit(f"No price for holdings {stale}: check the ticker symbols in {path}")

    cash_before = float(pf["cash"])
    plan = decide(ranked, last, pf["holdings"], cash_before, top_n, sell_rank,
                  float(c["pct_per_side"]), float(c["fixed_per_order"]),
                  float(c.get("price_buffer", 0.01)))
    table = build_table(pf, ranked, score, last, plan)
    md = render_md(pf, table, plan, asof, cash_before, top_n, sell_rank)

    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    stem = f"picks_{pf['name']}_{asof:%Y%m%d}"
    table.to_csv(out / f"{stem}.csv", index=False)
    (out / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved {out / stem}.csv / .md")
    if a.apply:
        apply_to_yaml(path, pf, plan)
        print(f"Updated {path} with the planned orders — correct it if your fills differ.")


if __name__ == "__main__":
    main()
