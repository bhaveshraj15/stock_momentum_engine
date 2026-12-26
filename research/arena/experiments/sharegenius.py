"""Mahesh Kaushik (ShareGenius) rules as one portfolio on point-in-time Nifty 100 stocks. Run from the project root."""
import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import numpy as np, pandas as pd
from research.arena.data import fix_corporate_actions
from research.arena.engine import Tax, pain
START = "2007-01-01"

def load(cut=None):
    raw = pd.read_parquet("data/master/arena_n100.parquet"); el = pd.read_parquet("data/master/arena_n100_elig.parquet")
    cols = [c for c in el.columns if c in raw["Close"].columns]
    raw = raw[raw["Close"][cols].notna().sum(axis=1) > 20]
    if cut: raw = raw[:cut]
    c0 = raw["Close"][cols]; c, o, _ = fix_corporate_actions(c0, raw["Open"][cols]); k = c / c0
    top, bot = np.maximum(o.fillna(c), c), np.minimum(o.fillna(c), c)
    h = np.minimum(np.maximum((raw["High"][cols] * k), top), top * 1.15); l = np.maximum(np.minimum((raw["Low"][cols] * k), bot), bot * .85)
    return prep(c, o, h, l, el[cols].reindex(c.index).fillna(False).astype(bool) & c.notna())

def prep(c, o, h, l, el):
    d = dict(idx=c.index, names=list(c.columns), C=c.ffill().to_numpy(float), O=o.fillna(c).to_numpy(float), H=h.to_numpy(float), L=l.to_numpy(float), raw=c.notna().to_numpy())
    cf = c.ffill(); hist = c.notna().cumsum() > 260
    d["E"] = (el & hist).to_numpy()
    x = cf.diff(); up = x.clip(lower=0).ewm(alpha=1/14, min_periods=14).mean(); dn = (-x).clip(lower=0).ewm(alpha=1/14, min_periods=14).mean()
    d["rsi"] = (100 - 100 / (1 + up / dn)).to_numpy()
    d["hi20"], d["lo20"], d["lo252"] = h.rolling(20).max().to_numpy(), l.rolling(20).min().to_numpy(), l.rolling(252, min_periods=250).min().to_numpy()
    m = {n: cf.rolling(n).mean() for n in (5, 10, 15, 50, 100, 200, 750)}
    above = np.logical_and.reduce([(cf > m[n]).to_numpy() for n in (5, 10, 15, 50, 100)])
    d["brk"] = above & (cf > m[200]).to_numpy() & (cf.shift(1) <= m[200].shift(1)).to_numpy()
    d["posi"] = ((cf > m[200]) & (h.rolling(252, min_periods=250).max() / l.rolling(252, min_periods=250).min() < 2) & (cf <= 1.15 * m[750])).to_numpy()
    C, H = d["C"], np.where(np.isnan(d["H"]), -np.inf, d["H"]); T, N = C.shape
    car = np.full((T, N), np.nan); cs = np.vstack([np.zeros(N), np.cumsum(np.nan_to_num(C), 0)])
    a = np.column_stack([np.lib.stride_tricks.sliding_window_view(H[:, j], 250).argmax(-1) for j in range(N)])   # one stock at a time: little memory
    t = np.arange(249, T)[:, None]; s = t - 249 + a
    car[249:] = (cs[t + 1, np.arange(N)] - cs[s, np.arange(N)]) / (t + 1 - s)
    st = np.zeros((T, N), int)                    # his wording: today's CAR against yesterday's CAR, days in a row
    for i in range(1, T): st[i] = np.where(car[i] > car[i-1], st[i-1] + 1, 0)
    d["streak"] = st
    wk = c.index.to_period("W"); d["wend"] = np.r_[wk[1:] != wk[:-1], True]
    ws = pd.Series(wk.astype(str)); d["whigh"] = h.groupby(ws.to_numpy()).cummax().to_numpy()
    fy = c.index.year + (c.index.month >= 4); d["fy"] = np.r_[fy[1:] != fy[:-1], False]
    return d

def sim(d, rule, frac=.1, cap=5e4, start=START, end=None, tax=True, cost=1., seed=0, fixed_amt=None, fee=10.):
    C, O, H, L, E, idx = (d[k] for k in "C O H L E idx".split()); N = C.shape[1]
    a = idx.searchsorted(pd.Timestamp(start)); b = len(idx) if end is None else idx.searchsorted(pd.Timestamp(end), side="right")
    rng = np.random.default_rng(seed); T = Tax(tax); cash = cap; pos = {}; loss = np.zeros(N); armed = np.zeros(N, bool); low = np.full(N, np.nan)
    pct, fx = .0017 * cost, fee * cost; dc = 1.06 ** (1/252) - 1; ntr = 0; nav, inv, log = [], [], []; orders = []; gtt = []; gcount = 0
    boh = {"boh1": (1.2, 1.075), "boh2": (1.4, 1.175)}.get(rule)
    lastrow = np.maximum.accumulate(np.where(d["raw"], np.arange(len(C))[:, None], -1), 0)
    def sell(i, p, t, why):
        nonlocal cash, ntr
        q, avg = pos[i]["q"], pos[i]["avg"]; cash += q * p * (1 - pct) - fx; T.sell(i, q, p, t, False); ntr += 1
        g = q * (p - avg); log.append((idx[t], d["names"][i], why, g, p / avg - 1, t - pos[i]["t0"])); del pos[i]
        if rule == "car": loss[i] = max(loss[i] - g, 0)
    for t in range(a, b):
        cash *= 1 + dc; T.g[4] += max(cash * dc, 0)
        for i in list(pos):
            p = pos[i]
            if t - lastrow[t, i] >= 5: sell(i, C[t, i], t, "gone"); continue
            if not d["raw"][t, i]: continue
            n, avg = p["n"], p["avg"]
            tgt = {"dukan": 1.0628, "car": 1.0628, "swing": (1.2, 1.15, 1.1, 1.05)[min(n, 4) - 1], "breakout": 1.1, "posi": 1.2}.get(rule) or boh[1]
            tgt = avg * tgt + (loss[i] / p["q"] if rule == "car" else 0)
            if rule == "posi" and L[t, i] <= avg * .9: sell(i, min(O[t, i], avg * .9), t, "stop"); continue
            if H[t, i] >= tgt: sell(i, max(O[t, i], tgt), t, "target"); continue
            if rule == "car" and C[t, i] <= avg * .8: sell(i, C[t, i], t, "stop"); continue
            if rule == "posi" and t - p["t0"] >= 62: sell(i, C[t, i], t, "time")
        live = gtt if rule == "car" else orders; done = []
        for o in live:
            i, kind, px, amt = o
            if not d["raw"][t, i]: continue
            if kind == "limit":
                if L[t, i] > px: continue
                p = min(O[t, i], px)
            elif kind == "stop":
                if H[t, i] < px: continue
                p = max(O[t, i], px)
            else: p = O[t, i]
            done.append(o); q = round(amt / px) if fixed_amt else np.floor((amt - fx) / (p * (1 + pct)))
            if q < 1 or q * p * (1 + pct) + fx > cash: continue
            cash -= q * p * (1 + pct) + fx; T.buy(i, q, p, t); ntr += 1; armed[i] = False
            z = pos.setdefault(i, dict(q=0, avg=0., n=0, t0=t)); z["avg"] = (z["avg"] * z["q"] + p * q) / (z["q"] + q); z["q"] += q; z["n"] += 1; z["last"] = p
            log.append((idx[t], d["names"][i], "buy", 0, 0, 0))
        gtt = [o for o in gtt if o not in done]
        if tax and d["fy"][t]: cash -= T.year_end()
        hv = sum(p["q"] * C[t, i] for i, p in pos.items()); v = cash + hv; nav.append(v); inv.append(hv / v if v > 0 else 0)
        amt = fixed_amt or v * frac; new = []; ok = E[t]
        if rule == "dukan":
            c = [i for i in np.flatnonzero(ok & (d["rsi"][t] < 35)) if i not in pos]
            if c and cash > .25 * v: i = min(c, key=lambda i: d["rsi"][t, i]); new.append((i, "limit", C[t, i], amt))
            av = [i for i, p in pos.items() if p["n"] < 7 and d["rsi"][t, i] < 35 - 5 * p["n"] and C[t, i] <= p["last"] * .9686 and C[t, i] >= p["avg"] * .8]
            if av: i = min(av, key=lambda i: C[t, i] / pos[i]["last"]); new.append((i, "limit", C[t, i], amt))
        elif rule == "car":
            if d["wend"][t]:
                gtt = [(i, "stop", d["whigh"][t, i], amt) for i in rng.permutation(np.flatnonzero(ok & (d["streak"][t] >= 10)))]; gcount += len(gtt)
        elif rule == "swing":
            armed |= L[t] <= d["lo20"][t]
            new = [(i, "stop", d["hi20"][t, i], amt) for i in rng.permutation(np.flatnonzero(armed & ok)) if i not in pos or (pos[i]["n"] < 4 and d["hi20"][t, i] < pos[i]["avg"])]
        elif boh:
            fresh = L[t] <= d["lo252"][t]; low = np.where(fresh, L[t], low); armed = (armed & ~(H[t] >= low * boh[0])) | fresh
            new = [(i, "stop", low[i] * boh[0], amt) for i in rng.permutation(np.flatnonzero(armed & ok)) if i not in pos or (pos[i]["n"] < 4 and low[i] * boh[0] <= pos[i]["avg"] * .8)]
        else:
            new = [(i, "open", C[t, i], amt) for i in rng.permutation(np.flatnonzero(d["brk" if rule == "breakout" else "posi"][t] & ok)) if i not in pos]
        orders = new
    s = pd.Series(nav, idx[a:b]); end_v = s.iloc[-1]
    if tax:
        g = T.g.copy(); [T.sell(i, p["q"], C[b-1, i], b-1, False, g) for i, p in list(pos.items())]; end_v -= max(T.due(g)[0], 0)
    r = dict(nav=s, inv=np.array(inv), end_value=end_v, trades_yr=ntr / (len(s) / 250), log=log, gtt=gcount, pos={d["names"][i]: (p["q"], p["avg"], C[b-1, i] / p["avg"] - 1) for i, p in pos.items()})
    return r

D = None
def init(path):
    global D; import pickle; D = pickle.load(open(path, 'rb'))
def job(a):
    rule, lab, kw, per, (s, e), seed = a
    s = pd.Timestamp(s) + pd.DateOffset(months=seed)
    r = sim(D, rule, start=s, end=e, seed=seed, **kw); p = pain(r); n = r["nav"]; x = n.pct_change().dropna() - .06/252
    ex = [l for l in r["log"] if l[2] != "buy"]; op = [v[2] for v in r["pos"].values()]
    return dict(rule=rule, size=lab, per=per, seed=seed, cagr=p["cagr"], maxdd=p["maxdd"], sharpe=x.mean()/x.std()*252**.5, sortino=x.mean()/np.sqrt((np.minimum(x,0)**2).mean())*252**.5,
        invested=p["invested"], trades_yr=p["trades_yr"], win=np.mean([l[4] > 0 for l in ex]) if ex else np.nan, days=np.median([l[5] for l in ex]) if ex else np.nan, open_n=len(op), open_med=np.median(op) if op else np.nan, open_worst=min(op) if op else np.nan)

if __name__ == "__main__":
    RULES = ["dukan", "car", "swing", "boh1", "boh2", "breakout", "posi"]
    PER = {"all": (START, None), "dev": (START, "2020-12-31"), "later": ("2021-01-01", None)}
    J = [(r, "50k", {}, p, w, s) for r in RULES for p, w in PER.items() for s in range(6)]
    J += [(r, "50k_nocost_notax", dict(cost=0., tax=False), "all", PER["all"], s) for r in RULES for s in range(3)]
    J += [("dukan", "his_size", dict(cap=2e5, frac=1/40), p, w, s) for p, w in PER.items() for s in range(6)] + [("car", "his_size", dict(cap=11e5, frac=1/50), p, w, s) for p, w in PER.items() for s in range(6)]
    import pickle, tempfile, os; f = os.path.join(tempfile.gettempdir(), 'sg_prep.pkl'); pickle.dump(load(), open(f, 'wb'))
    with Pool(6, initializer=init, initargs=(f,)) as p: R = pd.DataFrame(p.map(job, J, chunksize=1))
    R.to_csv("output/arena/sharegenius.csv", index=False); pd.set_option("display.width", 220)
    print(R.groupby(["size", "per", "rule"]).median(numeric_only=True).drop(columns="seed").round(3).to_string())
    print(R[R.per == "all"].groupby(["size", "rule"])[["cagr", "maxdd"]].agg(["min", "max"]).round(3).to_string())
