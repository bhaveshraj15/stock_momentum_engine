"""Second opinion: the chosen mix rebuilt in plain pandas, sharing no code with engine.py.

    python -m research.arena.independent

It recomputes the score from prices, then keeps daily weights instead of share counts: no whole-share rounding,
no fixed fee, no tax. Compare with engine.run(tax=False, whole shares) - they should land close, not equal.
"""
import numpy as np
import pandas as pd

from research.arena.data import ASSETS, M, STOCKS


def main(top=15, sma=100, cost=.0037):                         # 0.17% plus Rs 10 on an order of about Rs 5,000
    s, a = pd.read_parquet(STOCKS).loc[:"2026-12-17"], pd.read_parquet(ASSETS)
    z = np.load(M / "lab_signals.npz")
    names = list(z["names"])
    close = s["Close"].astype(float)
    elig = pd.DataFrame(z["elig"], close.index.union(pd.read_parquet(STOCKS).index)[z["weeks"]], names)   # membership only
    lr = np.log(close).diff().clip(-.4, .4)
    from research.resmom import markets
    member = markets.load("n500")["elig"].reindex(columns=names).loc[:close.index[-1]]
    mkt = lr.where(member).mean(axis=1)
    index = pd.read_parquet(M / "lab_index.parquet")["n500"].reindex(close.index).ffill()
    on = (index > index.rolling(sma).mean())
    core = a["Close"][["NIFTY50", "GOLD", "NASDAQ100"]].reindex(close.index).ffill()
    px = pd.concat([close.ffill(), core], axis=1)
    op = pd.concat([s["Open"].astype(float), a["Open"][core.columns].reindex(close.index)], axis=1)
    weeks = [d for d in elig.index if pd.Timestamp("2007-01-01") <= d <= close.index[-1]]
    industry = dict(zip(names, z["ind"]))
    w, wealth, scale, path = pd.Series(dtype=float), 1.0, 1.0, {}
    hist, peak, stopped = [], 0.0, None
    for n, d in enumerate(weeks[:-1]):
        t = close.index.get_loc(d)
        k = int(np.flatnonzero(elig.index == d)[0])
        # score from scratch
        y = lr.iloc[max(0, t - 755):t + 1]
        m = mkt.iloc[max(0, t - 755):t + 1]
        cov = y.sub(y.mean()).mul(m - m.mean(), axis=0).sum() / (y.notna().sum() - 1)
        beta = cov / m.var()
        res = lr.iloc[t - 251:t - 20].sub(np.outer(mkt.iloc[t - 251:t - 20], beta))
        score = res.mean() / res.std(ddof=0)
        score = score[(res.notna().sum() >= 208) & elig.loc[d]].dropna().sort_values(ascending=False)
        rank = pd.Series(np.arange(1, len(score) + 1), score.index)
        if len(hist) > 60:
            v = np.std(np.diff(np.log(hist[-61:]))) * np.sqrt(252) / max(scale, .2)
            new = min(1, .12 / v)
        else:
            new = 1.0
        if hist:                                                   # brake: half size after a 10% fall
            peak = max(peak, hist[-1])
            fall = hist[-1] / peak - 1
            if stopped is None and fall <= -.10:
                stopped = n
            elif stopped is not None and (fall > -.05 or n - stopped >= 26):
                stopped, peak = None, hist[-1]
            if stopped is not None:
                new = min(new, .5)
        ratio = 1.0
        if abs(new - scale) > .15 or (new == 1 and scale < 1):
            ratio, scale = min(1, new / scale), new
        S = .7 * scale
        st, co = w[[x for x in w.index if x in industry]], w[[x for x in w.index if x not in industry]]
        if on[d]:
            lim = 2 * top if k % 4 == 0 else 4 * top
            st = st[[x for x in st.index if rank.get(x, 1e9) <= lim]] * ratio
            if st.sum() > S * 1.25:
                st = st * S / st.sum()
            free, slots = S - st.sum(), top - len(st)
            if slots > 0 and free > .005:
                cnt = pd.Series([industry[x] for x in st.index]).value_counts().to_dict()
                new_names = []
                for x in score.index:
                    if len(new_names) == slots:
                        break
                    if x not in st.index and cnt.get(industry[x], 0) < 3:
                        new_names.append(x)
                        cnt[industry[x]] = cnt.get(industry[x], 0) + 1
                st = pd.concat([st, pd.Series(free / slots, new_names)])
        else:
            st = st.iloc[:0]
        tgt_core = pd.Series(.3 * scale / 3, core.columns)
        co = tgt_core if (len(co) == 0 or (k % 52 == 0 and ((co - tgt_core).abs() > .25 * tgt_core).any())) else co * ratio
        tgt = pd.concat([st, co])
        # sell/buy at the next open, then hold to the next week end
        e = close.index.get_loc(weeks[n + 1])
        o = op.iloc[t + 1].fillna(px.iloc[t + 1])
        wealth *= 1 + float((w * (o[w.index] / px.iloc[t][w.index] - 1)).sum()) if len(w) else 1
        turn = tgt.sub(w, fill_value=0).abs().sum()
        wealth *= 1 - turn * cost
        g = px.iloc[t + 1:e + 1][tgt.index] / o[tgt.index]
        cash = 1 - tgt.sum()
        v = g.mul(tgt).sum(axis=1) + cash * 1.06 ** (np.arange(1, len(g) + 1) / 252)
        for q, x in v.items():
            path[q] = wealth * x
            hist.append(wealth * x)
        wealth *= v.iloc[-1]
        w = g.iloc[-1] * tgt / v.iloc[-1]
    return pd.Series(path)


if __name__ == "__main__":
    from research.arena.engine import pain, run
    from research.arena.finalists import BASE, build
    ind = main()
    eng = run(build(BASE, 15, 100, 0), "2007-01-01", None, tax=False)["nav"]
    for lab, (a, b) in {"2007-20": ("2007", "2020"), "2021-26": ("2021", "2026"), "all": ("2007", "2026")}.items():
        out = []
        for n in (ind, eng):
            x = n.loc[a:b]
            y = (x.index[-1] - x.index[0]).days / 365.25
            out.append(f"{(x.iloc[-1] / x.iloc[0]) ** (1 / y) - 1:.1%} a year, worst drop {(x / x.cummax() - 1).min():.1%}")
        print(lab, "| independent:", out[0], "| engine:", out[1])
    j = pd.concat([ind, eng], axis=1).dropna().iloc[::5].pct_change().corr().iloc[0, 1]
    print("weekly return correlation", round(j, 3))
