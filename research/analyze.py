"""
research/analyze.py
-------------------
Read a sweep run directory and produce:

  1. robust ranking inside the train span (3y rolling windows, 2015-2022)
     score = 0.5 * median(excess) + 0.5 * p25(excess)
  2. plateau-smoothed score: mean score of the config and all its one-step
     neighbours (change one parameter by one grid step) — favours broad
     plateaus over isolated lucky cells
  3. walk-forward on calendar years: for each test year Y, pick the config
     with the best smoothed score over the trailing K years (Y-K..Y-1) using
     ONLY those years' results, then record its year-Y result. Stitched
     out-of-sample returns are the honest estimate of the tuning process.

Run:  python -m research.analyze output/robust/<run_dir> [--k 5]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load(run_dir: str) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{run_dir}/part_*.parquet"))],
                   ignore_index=True)
    if "error" in df:
        bad = df["error"].notna()
        if bad.any():
            print(f"{bad.sum()} failed configs, e.g. {df.loc[bad, 'error'].iloc[0]}")
        df = df[~bad].drop(columns="error")
    df["trend"] = np.where(df["s_use_trend_gate"], df["s_ema_fast"].astype(str) + "/" + df["s_ema_slow"].astype(str), "off")
    df["buf_mult"] = np.select([df["p_buffer"] == 0, df["p_buffer"] == df["p_top_n"]], [0.0, 1.0], 0.5)
    return df.reset_index(drop=True)


AXES = ["s_lookbacks", "s_mode", "s_skip_days", "trend", "s_use_minret_gate", "s_volume_weight",
        "s_rebalance", "p_top_n", "buf_mult", "p_weighting", "p_regime"]
STEP = {"s_skip_days": [0, 21], "s_volume_weight": [0.0, 0.3], "s_rebalance": ["weekly", "biweekly", "monthly"],
        "p_top_n": [5, 10, 15], "buf_mult": [0.0, 0.5, 1.0]}


def _grid(df: pd.DataFrame):
    """Integer codes per axis; ordered axes use STEP order, others sorted."""
    codes, doms = [], []
    for a in AXES:
        dom = [str(x) for x in STEP[a]] if a in STEP else sorted(df[a].astype(str).unique())
        m = {v: i for i, v in enumerate(dom)}
        codes.append(df[a].astype(str).map(m).to_numpy())
        doms.append(dom)
    return codes, [len(d) for d in doms]


def neighbour_mean(df: pd.DataFrame, col) -> pd.Series:
    """
    Mean of `col` over each config and its one-step neighbours along every
    axis (ordered axes: adjacent values; categorical axes: every other value).
    Vectorised over the dense parameter grid.
    """
    vals = df[col].to_numpy(dtype=float) if isinstance(col, str) else np.asarray(col, dtype=float)
    codes, shape = _grid(df)
    A = np.full(shape, np.nan)
    A[tuple(codes)] = vals
    ok = np.isfinite(A)
    X = np.where(ok, A, 0.0)
    S, Nn = X.copy(), ok.astype(float)
    for ax, a in enumerate(AXES):
        if a in STEP:
            for sh in (1, -1):
                Xs = np.roll(X, sh, axis=ax); Os = np.roll(ok, sh, axis=ax).astype(float)
                sl = [slice(None)] * X.ndim
                sl[ax] = 0 if sh == 1 else -1
                Xs[tuple(sl)] = 0; Os[tuple(sl)] = 0
                S += Xs; Nn += Os
        else:
            S += X.sum(axis=ax, keepdims=True) - X
            Nn += ok.sum(axis=ax, keepdims=True) - ok
    out = (S / np.maximum(Nn, 1))[tuple(codes)]
    return pd.Series(out, index=df.index)


def robust(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["score"] = 0.5 * df["w3_ex_med"] + 0.5 * df["w3_ex_p25"]
    df["score_nb"] = neighbour_mean(df, "score")
    return df


def walk_forward(df: pd.DataFrame, k: int = 5, first_test: int = 2016, smooth: bool = True):
    years = sorted(int(c[1:5]) for c in df.columns if c.startswith("y") and c.endswith("_ex"))
    rec = []
    for Y in [y for y in years if y >= first_test]:
        train = [y for y in years if Y - k <= y < Y]
        if len(train) < 3:
            continue
        ex = df[[f"y{y}_ex" for y in train]]
        sc = 0.5 * ex.median(axis=1) + 0.5 * ex.quantile(0.25, axis=1)
        tmp = df.assign(_sc=sc)
        if smooth:
            tmp["_sc"] = neighbour_mean(tmp, "_sc")
        best = tmp["_sc"].idxmax()
        r = df.loc[best]
        rec.append({"year": Y, "chosen": "|".join(str(r[a]) for a in AXES), "train_score": tmp.loc[best, "_sc"],
                    "oos_cagr": r[f"y{Y}_cagr"], "oos_ex": r[f"y{Y}_ex"],
                    "ew_cagr": r[f"y{Y}_cagr"] - r[f"y{Y}_ex"]})
    return pd.DataFrame(rec)


def _trail_score(df, train):
    ex = df[[f"y{y}_ex" for y in train]]
    return 0.5 * ex.median(axis=1) + 0.5 * ex.quantile(0.25, axis=1)


def walk_forward_marginal(df: pd.DataFrame, k: int = 5, first_test: int = 2016):
    """Pick each axis value by its mean trailing score across all other params."""
    years = sorted(int(c[1:5]) for c in df.columns if c.startswith("y") and c.endswith("_ex"))
    key = df[AXES].astype(str).agg("|".join, axis=1)
    rec = []
    for Y in [y for y in years if y >= first_test]:
        train = [y for y in years if Y - k <= y < Y]
        sc = _trail_score(df, train)
        choice = {a: df.assign(_s=sc).groupby(df[a].astype(str))["_s"].mean().idxmax() for a in AXES}
        hit = df[key == "|".join(choice[a] for a in AXES)]
        if hit.empty:
            continue
        r = hit.iloc[0]
        rec.append({"year": Y, "chosen": "|".join(choice[a] for a in AXES),
                    "oos_cagr": r[f"y{Y}_cagr"], "oos_ex": r[f"y{Y}_ex"],
                    "ew_cagr": r[f"y{Y}_cagr"] - r[f"y{Y}_ex"]})
    return pd.DataFrame(rec)


def walk_forward_ensemble(df: pd.DataFrame, k: int = 5, top: int = 50, first_test: int = 2016):
    """Blend (equal capital) the top-`top` configs by trailing plateau score."""
    years = sorted(int(c[1:5]) for c in df.columns if c.startswith("y") and c.endswith("_ex"))
    rec = []
    for Y in [y for y in years if y >= first_test]:
        train = [y for y in years if Y - k <= y < Y]
        sc = neighbour_mean(df, _trail_score(df, train))
        sel = df.loc[sc.nlargest(top).index]
        rec.append({"year": Y, "oos_cagr": sel[f"y{Y}_cagr"].mean(),
                    "oos_ex": sel[f"y{Y}_ex"].mean(),
                    "ew_cagr": (sel[f"y{Y}_cagr"] - sel[f"y{Y}_ex"]).iloc[0],
                    "top_axes": "; ".join(f"{a}={sel[a].astype(str).mode().iloc[0]}" for a in AXES)})
    return pd.DataFrame(rec)


def _geo(x):
    return float(np.prod(1 + np.asarray(x)) ** (1 / len(x)) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    df = robust(load(a.run_dir))
    out = Path(a.run_dir)
    df.to_parquet(out / "scored.parquet")
    cols = AXES + ["score", "score_nb", "w3_ex_med", "w3_ex_p25", "w3_win", "w3_cagr_med", "w3_dd_med",
                   "w3_turnover", "train_cagr", "train_dd", "train_sharpe"]
    print(f"{len(df)} configs")
    print("\nTOP 15 by plateau-smoothed score")
    print(df.sort_values("score_nb", ascending=False)[cols].head(15).round(3).to_string())
    print("\nTOP 10 by raw score")
    print(df.sort_values("score", ascending=False)[cols].head(10).round(3).to_string())
    print("\nMarginal effect of each axis on score (mean over all other params)")
    for a_ in AXES:
        print(f"  {a_:18s}", df.groupby(a_)["score"].mean().round(4).to_dict())
    for smooth in (True, False):
        wf = walk_forward(df, k=a.k, smooth=smooth)
        wf.to_csv(out / f"walkforward_k{a.k}_{'smooth' if smooth else 'raw'}.csv", index=False)
        g = np.prod(1 + wf["oos_cagr"]) ** (1 / len(wf)) - 1
        e = np.prod(1 + wf["ew_cagr"]) ** (1 / len(wf)) - 1
        print(f"\nWALK-FORWARD (k={a.k}, smooth={smooth}): geo OOS {g:.3%} vs EW {e:.3%}  years beaten {(wf.oos_ex>0).sum()}/{len(wf)}")
        print(wf.round(3).to_string())
    for name, wf in (("marginal", walk_forward_marginal(df, k=a.k)),
                     ("ensemble50", walk_forward_ensemble(df, k=a.k, top=50)),
                     ("ensemble500", walk_forward_ensemble(df, k=a.k, top=500))):
        wf.to_csv(out / f"walkforward_k{a.k}_{name}.csv", index=False)
        print(f"\nWALK-FORWARD {name} (k={a.k}): geo OOS {_geo(wf.oos_cagr):.3%} vs EW {_geo(wf.ew_cagr):.3%}  "
              f"years beaten {(wf.oos_ex>0).sum()}/{len(wf)}  mean ex {wf.oos_ex.mean():.3%}")
        print(wf.round(3).to_string())


if __name__ == "__main__":
    main()
