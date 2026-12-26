"""Weight tables (week x asset sleeve) for asset-class strategies. All causal: row k uses closes up to week k."""
from __future__ import annotations

import numpy as np
import pandas as pd

from research.arena import data as D, engine

CORE = ["NIFTY50", "GOLD", "NASDAQ100"]
_C = {}


def _minvar(S, cap=0.5, it=150):
    n = len(S)
    cap = max(cap, 1 / n)
    w = np.full(n, 1 / n)
    step = 1 / (np.linalg.eigvalsh(S).max() + 1e-12)
    for _ in range(it):
        v = w - step * (S @ w)
        lo, hi = v.min() - cap, v.max()
        for _ in range(40):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if np.clip(v - m, 0, cap).sum() > 1 else (lo, m)
        w = np.clip(v - (lo + hi) / 2, 0, cap)
    return w


def table(P, kind, every=4, offset=0, **kw):
    if kind not in ("rotation", "dual"):
        every = offset = 0                                      # only these depend on the trading week
    key = (id(P), kind, every, offset, tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in kw.items())))
    if key not in _C:
        f = None
        if kind == "minvar" and P is engine._P:                 # slow to build: keep on disk
            f = D.M / f"lab_minvar_{len(P.weeks)}_{'_'.join(f'{a}{b}' for a, b in sorted(kw.items()))}.npy"
        if f is not None and f.exists():
            _C[key] = np.load(f)
        else:
            _C[key] = _make(P, kind, every, offset, **kw)
            if f is not None:
                np.save(f, _C[key])
    return _C[key]


def _make(P, kind, every, offset, k=3, names=None, sma=200, hurdle=0.06, vol_days=63, weights=None):
    A = pd.DataFrame(P.A, columns=P.asset_names)
    use = np.array([n in (names or P.asset_names) for n in P.asset_names])
    r = A.pct_change(fill_method=None)
    wk = P.weeks
    at = lambda f: f.to_numpy()[wk]
    m6, m12 = at(A / A.shift(126) - 1), at(A / A.shift(252) - 1)
    vol = at(r.rolling(vol_days, min_periods=vol_days).std()) * np.sqrt(252)
    vol12 = at(r.rolling(252, min_periods=252).std()) * np.sqrt(252)
    px, up = at(A), at(A > A.rolling(sma, min_periods=sma).mean())
    # enough own history: a sleeve can be bought only after vol_days of prices
    have = np.isfinite(px) & use
    W = np.zeros(px.shape)
    R = r.to_numpy()
    prev = []
    for t in range(len(wk)):
        h = np.flatnonzero(have[t])
        if not len(h):
            continue
        if kind == "static":
            w = np.array([(weights or {}).get(P.asset_names[i], 0.0 if weights else 1.0) for i in h])
            W[t, h] = w / w.sum() if w.sum() > 0 else 0
        elif kind == "trend":                                   # each asset 1/n while above its average
            W[t, h] = np.where(up[t, h], 1 / len(h), 0)
        elif kind == "invvol":
            v = vol[t, h]
            g = np.isfinite(v) & (v > 0)
            if g.any():
                W[t, h[g]] = 1 / v[g] / (1 / v[g]).sum()
        elif kind == "invvol_trend":
            v = vol[t, h]
            g = np.isfinite(v) & (v > 0)
            if g.any():
                W[t, h[g]] = 1 / v[g] / (1 / v[g]).sum() * up[t, h[g]]
        else:
            mom = (m6[t, h] + m12[t, h]) / 2
            sc = mom if kind == "dual" else mom / vol12[t, h]
            g = np.isfinite(sc)
            o = h[g][np.argsort(-sc[g], kind="stable")]
            if kind in ("rotation", "dual"):                    # hold k, sell when rank > 2k; cash if below hurdle
                if t % every == offset or not prev:
                    good = [i for i in o if m12[t, i] > hurdle]
                    keep = [i for i in prev if i in good[:2 * k]][:k]
                    prev = keep + [i for i in good if i not in keep][:k - len(keep)]
                W[t, prev] = 1 / k
            else:                                               # riskparity / minvar over the k best
                o = np.array([i for i in o[:k]], int)
                if not len(o):
                    continue
                if kind == "riskparity":
                    w = 1 / vol[t, o]
                    w = w / w.sum()
                else:
                    X = np.nan_to_num(R[max(0, wk[t] - 125):wk[t] + 1][:, o])
                    S = np.cov(X, rowvar=False).reshape(len(o), len(o))
                    w = _minvar(.8 * S + .2 * np.diag(np.diag(S)))
                W[t, o] = np.where(m12[t, o] > hurdle, w, 0) if hurdle is not None else w
    return np.nan_to_num(W)
