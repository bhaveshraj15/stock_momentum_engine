"""
research/etf_data.py
--------------------
Builds a long INR price history for one ETF per asset class ("sleeve").
After an ETF exists its own (adjusted) prices are used; before that its
underlying index / commodity in INR is spliced in (scaled to meet the ETF).

Proxies are PRICE series: Indian sector indices miss ~1-1.5%/yr of
dividends; commodity proxies use front-month futures x USDINR.  A drag of
`PROXY_DRAG` per year is applied to non-Indian proxies for ETF fees + FX
spread.  Calendar = Indian trading days (NSE/BSE); foreign series are
forward-filled onto it (max 5 days).

    python -m research.etf_data          -> data/master/etf_sleeves.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

# sleeve: (ETF ticker or None, proxy spec)  proxy spec = (ticker, fx ticker or None)
SLEEVES = {
    "NIFTY50":   ("NIFTYBEES.NS", [("^NSEI", None), ("^BSESN", None)]),
    "NEXT50":    ("JUNIORBEES.NS", []),
    "MIDCAP":    (None, [("^NSEMDCP50", None)]),
    "BANK":      ("BANKBEES.NS", [("^NSEBANK", None)]),
    "PSUBANK":   ("PSUBNKBEES.NS", [("^CNXPSUBANK", None)]),
    "IT":        ("ITBEES.NS", [("^CNXIT", None)]),
    "PHARMA":    ("PHARMABEES.NS", [("^CNXPHARMA", None)]),
    "FMCG":      (None, [("^CNXFMCG", None)]),
    "AUTO":      ("AUTOBEES.NS", [("^CNXAUTO", None)]),
    "METAL":     (None, [("^CNXMETAL", None)]),
    "ENERGY":    (None, [("^CNXENERGY", None)]),
    "INFRA":     ("INFRABEES.NS", [("^CNXINFRA", None)]),
    "REALTY":    (None, [("^CNXREALTY", None)]),
    "CPSE":      ("CPSEETF.NS", [("^CNXPSE", None)]),
    "GOLD":      ("GOLDBEES.NS", [("GC=F", "USDINR=X")]),
    "SILVER":    ("SILVERBEES.NS", [("SI=F", "USDINR=X")]),
    "NASDAQ100": ("MON100.NS", [("^NDX", "USDINR=X")]),
    "SP500":     (None, [("^GSPC", "USDINR=X")]),
    # HNGSNGBEES prints are junk (illiquid, many +-20% one-day prints): index proxy only
    "HANGSENG":  (None, [("^HSI", "HKDINR=X")]),
}
PROXY_DRAG = 0.005
START = "2003-01-01"


def _dl(tickers):
    d = yf.download(sorted(set(tickers)), start=START, auto_adjust=True, progress=False, threads=True)
    return d["Close"], d["Open"]


def build(verbose: bool = False) -> pd.DataFrame:
    need = []
    for etf, prox in SLEEVES.values():
        if etf:
            need.append(etf)
        for t, fx in prox:
            need.append(t)
            if fx:
                need.append(fx)
    C, O = _dl(need)
    cal = C["^BSESN"].dropna().index.union(C["^NSEI"].dropna().index)
    cal = cal[cal >= pd.Timestamp(START)]
    closes, opens = {}, {}
    for name, (etf, prox) in SLEEVES.items():
        # proxy chain: first spec with data wins at each date, later specs extend backwards
        p = None
        for t, fx in prox:
            s = C[t].dropna()
            if fx:
                f = C[fx].dropna().reindex(s.index.union(C[fx].dropna().index)).ffill()
                s = (s * f.reindex(s.index)).dropna()
                drag = (1 - PROXY_DRAG) ** (1 / 252)
                s = s * drag ** np.arange(len(s))
            s = s.reindex(cal, method="ffill", limit=5).dropna().iloc[5:]
            if p is None:
                p = s
            else:
                first = p.index[0]
                older = s[s.index < first]
                if len(older) and first in s.index:
                    p = pd.concat([older * p.iloc[0] / s.loc[first], p])
        po = None
        if etf:
            e = C[etf].reindex(cal).dropna()
            eo = O[etf].reindex(e.index)
            # drop leading junk (ETF first days are often illiquid)
            e, eo = e.iloc[5:], eo.iloc[5:]
            if p is not None and len(e):
                first = e.index[0]
                older = p[p.index < first]
                if len(older) and first in p.index:
                    k = e.iloc[0] / p.loc[first]
                    c = pd.concat([older * k, e])
                    o = pd.concat([older * k, eo])
                else:
                    c, o = e, eo
            else:
                c, o = e, eo
        else:
            # proxy-only sleeve: rescale the index level to ETF-like unit prices
            # (last value 100) so whole-unit sizing is realistic; returns unchanged
            k = 100.0 / p.iloc[-1]
            c, o = p * k, p * k         # proxy: open = close (fill at next close)
        c, nfix = despike(c)
        c, n2 = despike(c, jump=0.5, back=0.2)
        c, n3 = despike(c, jump=0.12, back=0.03)
        nfix += n2 + n3
        if nfix and verbose:
            print(f"  {name}: removed {nfix} spike prints")
        o = o.reindex(c.index)
        o = o.where((o / c - 1).abs() < 0.08)
        closes[name], opens[name] = c, o
    Cdf = pd.DataFrame(closes).reindex(cal)
    Odf = pd.DataFrame(opens).reindex(cal)
    Odf = Odf.where(Odf > 0)
    bench = C["^BSESN"].reindex(cal).ffill()
    Cdf["^BSESN"] = bench; Odf["^BSESN"] = bench
    V = pd.DataFrame(1.0, index=cal, columns=Cdf.columns)
    raw = pd.concat({"Close": Cdf, "Open": Odf, "Volume": V}, axis=1)
    return raw


def despike(c: pd.Series, jump=0.20, back=0.10) -> tuple[pd.Series, int]:
    """Remove one/two-day prints that jump > `jump` and come back within `back`."""
    c = c.copy(); n = 0
    for _ in range(5):
        v = c.dropna(); a = v.to_numpy(); bad = []
        for i in range(1, len(a) - 3):
            for k in (1, 2, 3):
                if abs(a[i] / a[i - 1] - 1) > jump and abs(a[i + k] / a[i - 1] - 1) < back:
                    bad.extend(v.index[i:i + k]); break
        if not bad:
            break
        n += len(bad)
        c.loc[bad] = np.nan
        c = c.where(c.isna() & c.index.isin(bad) == False, c.ffill())
    return c, n


def sleeve_starts(raw):
    c = raw["Close"]
    return {k: str(c[k].first_valid_index().date()) for k in c.columns}


if __name__ == "__main__":
    raw = build(verbose=True)
    raw.to_parquet("data/master/etf_sleeves.parquet")
    print(raw.shape)
    for k, v in sleeve_starts(raw).items():
        print(f"{k:10s} {v}")
    r = raw["Close"].pct_change(fill_method=None)
    big = [(t, str(d.date()), round(r.at[d, t], 3)) for t in r.columns for d in r.index[(r[t].abs() > 0.15)]]
    print("one-day moves >15%:", big)
