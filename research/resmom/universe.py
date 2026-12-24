"""Point-in-time index membership for Nifty 50 / 100 / 500, rebuilt from archived lists.

Sources (data/universe_history/; CSV files are not in git - run `python -m research.resmom.lists`):
  snapshots/{n100,next50,n500}_<wayback timestamp>.csv  official NSE constituent CSVs (Wayback Machine)
  nifty50_changes.csv + nifty50_members_2012-11-01.txt  exact Nifty 50 history (see README.md there)
  symbolchange.csv                                      NSE symbol renames (old -> new, effective date)

Membership on a date = the most recent snapshot on or before it (first snapshot before
that). Nifty 100 also uses (exact Nifty 50) + (Next 50 snapshot) when that is newer than
the latest Nifty 100 snapshot. Snapshots are months to ~3 years apart, so membership
changes are picked up late; this is still free of the "today's winners" bias.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
UH = ROOT / "data" / "universe_history"

# renames not in NSE's symbolchange file (demergers / later renames), old -> current yfinance symbol
MANUAL = {"TATAMOTORS": "TMPV", "LTIM": "LTM", "MCDOWELL-N": "UNITDSPR", "IBULHSGFIN": "SAMMAANCAP",
          "INFRATEL": "INDUSTOWER", "SESAGOA": "VEDL", "SSLT": "VEDL", "TATAGLOBAL": "TATACONSUM",
          "ICICIPRULI": "ICICILIFE"}   # 23 Oct 2026: newer than the archived copy of the file


@lru_cache(None)
def rename_map() -> dict:
    df = pd.read_csv(UH / "symbolchange.csv", encoding="latin1", header=None,   # header row: harmless
                     names=["name", "old", "new", "date"]).dropna(subset=["old", "new"])
    df["date"] = pd.to_datetime(df["date"], format="%d-%b-%Y", errors="coerce")
    df = df.sort_values("date")
    m = {}
    for o, n in zip(df.old.str.strip(), df.new.str.strip()):
        if o != n:
            m[o] = n
    m.update(MANUAL)
    return m


def current_symbol(sym: str) -> str:
    """Follow rename chains to today's symbol (bare NSE symbol, no .NS)."""
    m, seen = rename_map(), set()
    s = sym.strip().upper()
    while s in m and s not in seen:
        seen.add(s)
        s = m[s]
    return s


@lru_cache(None)
def snapshots(kind: str) -> dict:
    """{date: frozenset(current symbols)} for kind in n100, next50, n500."""
    out = {}
    for f in sorted((UH / "snapshots").glob(f"{kind}_*.csv")):
        d = pd.Timestamp(f.stem.split("_")[1][:8])
        df = pd.read_csv(f)
        syms = df["Symbol"].dropna().astype(str)
        if "Series" in df.columns:          # drop dummy / non-equity lines if marked
            syms = syms[df["Series"].astype(str).str.strip().isin(["EQ", "BE", "nan"])]
        s = frozenset(current_symbol(x) for x in syms if not x.upper().startswith("DUMMY"))
        if len(s) >= 40:
            out[d] = s
    # collapse same-day duplicates
    return dict(sorted(out.items()))


@lru_cache(None)
def nifty50_exact() -> pd.DataFrame:
    """Exact Nifty 50 membership, from the change log (2012-11 onward).

    Empty when the hand-built change log is not on disk (it is not in git): Nifty 100 then
    uses the Nifty 100 snapshots only, and members('n50') is Nifty 100 minus Next 50.
    """
    if not (UH / "nifty50_changes.csv").exists():
        return {}
    base = set(current_symbol(x.replace(".NS", "")) for x in
               (UH / "nifty50_members_2012-11-01.txt").read_text().split())
    ch = pd.read_csv(UH / "nifty50_changes.csv", parse_dates=["effective_date"])
    ch = ch[ch.effective_date > "2012-11-01"].sort_values("effective_date")
    rows, cur = {pd.Timestamp("2012-11-01"): frozenset(base)}, set(base)
    for d, g in ch.groupby("effective_date"):
        for a in g.added.dropna():
            cur.add(current_symbol(a.replace(".NS", "")))
        for r in g.removed.dropna():
            cur.discard(current_symbol(r.replace(".NS", "")))
        rows[d] = frozenset(cur)
    return rows


def _asof(table: dict, d: pd.Timestamp):
    keys = [k for k in table if k <= d]
    k = max(keys) if keys else min(table)
    return k, table[k]


def members(index: str, d) -> frozenset:
    """Members of 'n50', 'n100' or 'n500' on date d (current symbols, no suffix)."""
    d = pd.Timestamp(d)
    if index == "n50":
        if not nifty50_exact():
            # change log not on disk (e.g. on CI): Nifty 50 = Nifty 100 minus Nifty Next 50,
            # from the archived lists in force on that date (exact for today's list)
            nx = snapshots("next50")
            if not nx:
                raise FileNotFoundError("Nifty 50 membership needs nifty50_changes.csv or the "
                                        "next50 snapshots (python -m research.resmom.lists)")
            return frozenset(_asof(snapshots("n100"), d)[1] - _asof(nx, d)[1])
        if d >= pd.Timestamp("2012-11-01"):
            return _asof(nifty50_exact(), d)[1]
        # before 2012-11: top of the Nifty 100 snapshot is not known -> use the 2012-11 list
        return nifty50_exact()[pd.Timestamp("2012-11-01")]
    if index == "n100":
        k1, s1 = _asof(snapshots("n100"), d)
        nx = snapshots("next50")
        if nx and min(nx) <= d:
            k2, s2 = _asof(nx, d)
            if k2 > k1 and d >= pd.Timestamp("2012-11-01") and nifty50_exact():
                return frozenset(s2 | members("n50", d))
        return s1
    if index == "n500":
        return _asof(snapshots("n500"), d)[1]
    raise ValueError(index)


def all_symbols() -> set:
    s = set()
    for k in ("n100", "next50", "n500"):
        for v in snapshots(k).values():
            s |= v
    for v in nifty50_exact().values():
        s |= v
    return s


def eligibility(index: str, dates: pd.DatetimeIndex, columns) -> pd.DataFrame:
    """Boolean frame: True where the column (yfinance symbol, '.NS') was a member that day."""
    cols = list(columns)
    bare = [c.replace(".NS", "") for c in cols]
    out = pd.DataFrame(False, index=dates, columns=cols)
    # membership only changes at snapshot / change dates: fill by period
    breaks = sorted(set([dates[0]] + [k for t in ("n100", "next50", "n500") for k in snapshots(t)] +
                        list(nifty50_exact())))
    breaks = [b for b in breaks if dates[0] <= b <= dates[-1]] or [dates[0]]
    if breaks[0] > dates[0]:
        breaks = [dates[0]] + breaks
    for i, b in enumerate(breaks):
        e = breaks[i + 1] if i + 1 < len(breaks) else dates[-1] + pd.Timedelta(days=1)
        m = members(index, b)
        sel = (dates >= b) & (dates < e)
        out.loc[sel, [c for c, x in zip(cols, bare) if x in m]] = True
    return out


if __name__ == "__main__":
    for idx in ("n50", "n100", "n500"):
        for d in ("2007-01-01", "2011-01-01", "2014-06-01", "2016-06-01", "2018-06-01",
                  "2020-06-01", "2022-06-01", "2024-06-01", "2026-12-01"):
            print(idx, d, len(members(idx, d)))
    print("all symbols:", len(all_symbols()))
