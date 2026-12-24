"""Download the archived official NSE index lists used for point-in-time membership.

    python -m research.resmom.lists        # -> data/universe_history/snapshots/*.csv, symbolchange.csv

Sources: every Wayback Machine capture of the official constituent CSVs (Nifty 100 / CNX 100,
Nifty Next 50, Nifty 500 / CNX 500) and NSE's symbol-change file. Files already on disk are
skipped, so re-running only fetches new captures. CSV files are not kept in git.

Not downloadable: data/universe_history/nifty50_changes.csv (hand-built Nifty 50 change log,
see that folder's README). Without it, Nifty 50 / Nifty 100 membership falls back to the
snapshots; the Nifty 500 strategy does not need it.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import time
import urllib.request

import pandas as pd

from research.resmom.universe import UH

FILES = {"n100": ["ind_nifty100list.csv", "ind_cnx100list.csv"],
         "next50": ["ind_niftynext50list.csv"],
         "n500": ["ind_nifty500list.csv", "ind_cnx500list.csv"]}
HOSTS = ["niftyindices.com/IndexConstituent/", "www.niftyindices.com/IndexConstituent/",
         "nseindia.com/content/indices/", "www.nseindia.com/content/indices/",
         "archives.nseindia.com/content/indices/"]
SYMBOL_CHANGES = "https://nsearchives.nseindia.com/content/equities/symbolchange.csv"
UA = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}


def _get(url: str, tries: int = 3) -> bytes:
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def _parse(b: bytes):
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    lines = b.decode("utf-8", "replace").splitlines()
    for i, line in enumerate(lines):                 # old files start with a title row
        if "Symbol" in line or "SYMBOL" in line:
            df = pd.read_csv(io.StringIO("\n".join(lines[i:])))
            df.columns = [c.strip() for c in df.columns]
            return df.rename(columns={"SYMBOL": "Symbol"})
    return None


def snapshots():
    out_dir = UH / "snapshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    got = 0
    for kind, names in FILES.items():
        for name in names:
            for host in HOSTS:
                cdx = (f"http://web.archive.org/cdx/search/cdx?url={host}{name}"
                       "&output=json&filter=statuscode:200&collapse=digest")
                try:
                    rows = json.loads(_get(cdx))[1:]
                except Exception:
                    continue
                for r in rows:
                    ts, orig = r[1], r[2]
                    f = out_dir / f"{kind}_{ts}.csv"
                    if f.exists():
                        continue
                    try:
                        df = _parse(_get(f"http://web.archive.org/web/{ts}id_/{orig}"))
                    except Exception as e:
                        print(f"  skip {kind} {ts}: {e}")
                        continue
                    if df is not None and "Symbol" in df.columns and len(df) >= 40:
                        df.to_csv(f, index=False)
                        got += 1
                    time.sleep(1)
    print(f"snapshots: {got} new, {len(list(out_dir.glob('*.csv')))} on disk")


def _renames(b: bytes) -> bytes:
    """The renames CSV, unpacked; raises if this is not the real file (e.g. a block page)."""
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    rows = re.findall(rb",[^,\r\n]+,[^,\r\n]+,\s*\d\d-[A-Za-z]{3}-\d{4}", b)      # older copies have no header
    if len(rows) < 500:
        raise ValueError("not the symbol-change file")
    return b


def symbol_changes():
    """NSE's rename file. NSE sometimes refuses cloud servers (HTTP 403): then keep the copy already
    on disk (cached on CI), or take the newest Wayback Machine copy. Only very recent renames can
    be missing from those."""
    f = UH / "symbolchange.csv"
    try:
        f.write_bytes(_renames(_get(SYMBOL_CHANGES, tries=2)))
        print("symbolchange.csv updated from NSE")
        return
    except Exception as e:
        print(f"WARNING: NSE did not serve symbolchange.csv ({e})")
    if f.exists():
        print("  using the copy already on disk")
        return
    cdx = ("http://web.archive.org/cdx/search/cdx?url=nsearchives.nseindia.com/content/equities/symbolchange.csv"
           "&output=json&filter=statuscode:200&limit=-1")
    ts, orig = json.loads(_get(cdx))[-1][1:3]
    f.write_bytes(_renames(_get(f"http://web.archive.org/web/{ts}id_/{orig}")))
    print(f"  using the Wayback Machine copy of {ts[:4]}-{ts[4:6]}-{ts[6:8]}")


if __name__ == "__main__":
    symbol_changes()
    snapshots()
