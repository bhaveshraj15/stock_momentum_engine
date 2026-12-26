"""Pareto front of yearly return (CAGR) against fall, from random_cash_stop.csv and random_stop20.csv (100 journeys, 4 frames). Run from the project root."""
import json; from pathlib import Path
import numpy as np, pandas as pd
a = pd.read_csv("output/arena/random_cash_stop.csv"); b = pd.read_csv("output/arena/random_stop20.csv")
b = b[b["stop"] == "order"].rename(columns={"stop": "var"}).assign(var="stop 20%")
d = pd.concat([a, b]); d = d[(d.frames == 4)]; ix = d[(d.agent == "Nifty 500 hold") & (d.n == 5)]; d = d[d.agent != "Nifty 500 hold"]
K = ["agent", "n", "var"]; assert (d.groupby(K).trial.nunique() == 100).all() and len(d) == 3000
R, M = (d.pivot(index="trial", columns=K, values=c) for c in ("ret", "maxdd"))
def front(r, m):
    """True where no other version has at least the same return AND at most the same fall (one strictly better)."""
    r, m = np.asarray(r), np.asarray(m); return np.array([not ((r >= x) & (m >= y) & ((r > x) | (m > y))).any() for x, y in zip(r, m)])
T = pd.DataFrame(dict(cagr=R.mean(), sd=R.std(), avg=M.mean(), worst=M.min(), final=d.groupby(K).final.median())).reindex(R.columns); assert T.index.equals(M.columns)
T["f_avg"], T["f_worst"] = front(T.cagr, T.avg), front(T.cagr, T.worst)
g = np.random.default_rng(1); A = np.zeros(len(T)); W = A.copy()
for _ in range(2000): i = g.integers(0, 100, 100); r = R.to_numpy()[i].mean(0); A += front(r, M.to_numpy()[i].mean(0)); W += front(r, M.to_numpy()[i].min(0))
T["p_avg"], T["p_worst"] = A / 2000, W / 2000
if __name__ == "__main__":
    pd.set_option("display.width", 200); print(T.sort_values("cagr", ascending=False).round(3).to_string())
    print("index", ix.ret.mean(), ix.maxdd.mean(), ix.maxdd.min(), ix.ret.std(), ix.final.median())
    T.reset_index().to_csv("output/arena/pareto.csv", index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 12}); INK, MUT = "#1f1f1e", "#6b6a66"
    COL = {"Return": "#0072B2", "Sharpe + step 5": "#D55E00", "Sortino + step 5": "#009E73"}; MK = {"none": "o", "cash 25%": "s", "stop 10%": "v", "stop 20%": "^", "both": "D"}
    NAME = {"none": "", "cash 25%": ", 25% cash", "stop 10%": ", 10% stop", "stop 20%": ", 20% stop", "both": ", cash + 10% stop"}
    # label offsets in points, set by eye so that names do not collide
    OFF = json.load(open(Path(__file__).with_name("pareto_labels.json")))
    fig, axs = plt.subplots(2, 1, figsize=(13, 16), facecolor="#fcfcfb")
    for ax, m, f, ttl, ixf in ((axs[0], "worst", "f_worst", "Worst fall in any of the 100 journeys", ix.maxdd.min()), (axs[1], "avg", "f_avg", "Average journey's biggest fall", ix.maxdd.mean())):
        ax.set_facecolor("#fcfcfb"); F = T[T[f]].sort_values(m, ascending=False); x = -F[m] * 100; y = F.cagr * 100
        ax.step(x, y, where="post", color="#8b8a85", lw=2, zorder=1)
        for (ag, n, v), r in T.iterrows():
            on = r[f]; ax.scatter(-r[m] * 100, r.cagr * 100, marker=MK[v], s=130 if on else 70, facecolor=COL[ag] if n == 5 else "#fcfcfb", edgecolor=COL[ag], linewidth=2, alpha=1 if on else .4, zorder=3 if on else 2)
            if on:
                dx, dy = OFF[m].get(f"{ag[:3]}{n}{v}", [10, 8]); ax.annotate(f"{ag.split()[0]}, {n} stocks{NAME[v]}", (-r[m] * 100, r.cagr * 100), (dx, dy), textcoords="offset points", ha="left" if dx > 0 else "right", va="center", color=INK, fontsize=11.5, zorder=4, arrowprops=dict(arrowstyle="-", color="#b5b4ae", lw=.8, shrinkB=6) if abs(dx) + abs(dy) > 30 else None)
        ax.scatter(-ixf * 100, ix.ret.mean() * 100, marker="X", s=130, color=INK, zorder=3); ax.annotate("Nifty 500 (baseline)", (-ixf * 100, ix.ret.mean() * 100), (-12, 0), textcoords="offset points", ha="right", va="center", color=INK, fontsize=11.5)
        ax.set_title(ttl, loc="left", fontsize=15, fontweight="bold", color=INK, pad=10); ax.set_xlabel("Drawdown (% below the previous peak, further left is safer)", color=MUT); ax.set_ylabel("CAGR (% per year, after costs and tax)", color=MUT)
        ax.grid(color="#e6e5e0", lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=MUT, length=0); [z.set_visible(False) for z in ax.spines.values()]; ax.set_ylim(9, 29.5); ax.set_xlim(left=15.5 if m == "worst" else 11.5); ax.set_yticks(range(10, 30, 2))
        ax.xaxis.set_major_formatter(lambda q, _: f"-{q:.0f}%"); ax.yaxis.set_major_formatter(lambda q, _: f"{q:.0f}%")
    H = [Line2D([], [], marker="o", ls="", ms=10, color=c, label=k) for k, c in COL.items()] + [Line2D([], [], marker="o", ls="", ms=10, mfc=INK, mec=INK, label="5 stocks (filled)"), Line2D([], [], marker="o", ls="", ms=10, mfc="none", mec=INK, mew=2, label="10 stocks (hollow)")]
    H += [Line2D([], [], marker=MK[k], ls="", ms=9, color=MUT, label=l) for k, l in (("none", "no change"), ("cash 25%", "25% cash"), ("stop 10%", "10% stop"), ("stop 20%", "20% stop"), ("both", "cash + 10% stop"))] + [Line2D([], [], color="#8b8a85", lw=2, label="Pareto front")]
    fig.legend(handles=H, loc="upper left", bbox_to_anchor=(.055, .945), ncol=6, frameon=False, fontsize=11.5, labelcolor=INK, columnspacing=1.4, handletextpad=.3)
    fig.text(.06, .972, "Return against drawdown: 30 versions of the strategy", fontsize=20, fontweight="bold", color=INK); fig.text(.06, .953, "Mean of 100 random-order journeys, Rs 50,000 once, 20 years each. Upper left is best. Faded points are beaten by another version on both counts.", fontsize=12, color=MUT)
    fig.subplots_adjust(left=.075, right=.97, top=.865, bottom=.045, hspace=.2); fig.savefig("output/arena/pareto.png", dpi=110)
