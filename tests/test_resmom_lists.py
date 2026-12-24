"""The renames file must survive NSE refusing the download (HTTP 403 on GitHub runners)."""
import gzip
import json
import urllib.error

import pytest

from research.resmom import lists as L

GOOD = b"X,A,B,01-JAN-2020\n" * 600


def fake_get(nse, seen):
    def get(url, tries=3):
        seen.append(url)
        if "web.archive.org/cdx" in url:
            return json.dumps([["urlkey", "timestamp", "original"], ["k", "20260917135539", "https://x/s.csv"]]).encode()
        if "web.archive.org/web" in url:
            return gzip.compress(GOOD)
        if isinstance(nse, Exception):
            raise nse
        return nse
    return get


@pytest.mark.parametrize("nse", [urllib.error.HTTPError("u", 403, "Forbidden", None, None), b"<html>blocked</html>"])
def test_blocked_uses_wayback_then_disk(tmp_path, monkeypatch, nse):
    seen = []
    monkeypatch.setattr(L, "UH", tmp_path)
    monkeypatch.setattr(L, "_get", fake_get(nse, seen))
    L.symbol_changes()
    f = tmp_path / "symbolchange.csv"
    assert f.read_bytes() == GOOD
    f.write_bytes(b"cached")
    seen.clear()
    L.symbol_changes()
    assert f.read_bytes() == b"cached" and not any("archive.org" in u for u in seen)


def test_nse_copy_is_preferred(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(L, "UH", tmp_path)
    monkeypatch.setattr(L, "_get", fake_get(GOOD, seen))
    L.symbol_changes()
    assert (tmp_path / "symbolchange.csv").read_bytes() == GOOD and len(seen) == 1
