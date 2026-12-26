"""Mean, spread, score and min/max of the window returns in windows.csv. Run from the project root."""
import pandas as pd
d = pd.read_csv("output/arena/windows.csv"); pd.set_option("display.width", 200); T = {}
for k in ("1y", "3y", "5y"):
    q = d[d.kind == k]; r = q.pivot(index="start", columns="name", values="ret"); h = r["hold_nifty500"]
    g = pd.DataFrame(dict(n=r.count(), mean=r.mean(), sd=r.std(), score=(r.mean() - .06) / r.std(), min=r.min(), max=r.max(), ratio=r.min() / r.max(), money_ratio=((1 + r.min()) / (1 + r.max())) ** (1 if k == "1y" else int(k[0])),
        lost=(r < 0).sum(), beat500=r.sub(h, axis=0).gt(0).sum(), worst_fall=q.groupby("name").maxdd.min(), worst_start=r.idxmin(), best_start=r.idxmax()))
    print(k); print(g.sort_values("score", ascending=False).round(3).to_string())
