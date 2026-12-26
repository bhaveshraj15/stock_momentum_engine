import sys; from pathlib import Path; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
from multiprocessing import Pool
import numpy as np, pandas as pd
from research.arena.finalists import build, BASE, FINAL, MEMBERS
from research.arena.engine import DEV, LATER, Blend, StockBook, pain, run
PER={"all":(DEV[0],None),"dev":DEV,"later":LATER}
F=[1,.9,.8,.75,.7,.67,.6,.5]
def ratios(n):
    r=n.pct_change().dropna(); x=r-.06/252
    return x.mean()/r.std()*252**.5, x.mean()/np.sqrt((np.minimum(x,0)**2).mean())*252**.5
def f(a):
    kind,fr,m,per,cost=a
    if kind=="live": s=Blend([(fr,StockBook("residual",15,sma=100,cap=3,sched="monthturn"))])
    elif kind=="similar": s=Blend([(fr,StockBook("residual",m[0],sma=m[1],sched=m[2]))])
    else: s=build({**BASE,**FINAL["calm_mix"]},*m)
    r=run(s,*PER[per],cost_mult=cost); p=pain(r); sh,so=ratios(r["nav"])
    y=r["nav"].resample("YE").last().pct_change()
    return dict(kind=kind,stocks=fr,per=per,cost=cost,**{k:p[k] for k in("cagr","maxdd","worst12m","lose12m","invested","trades_yr")},sh=sh,so=so,**{f"y{Y}":y[y.index.year==Y].sum() if (y.index.year==Y).any() else np.nan for Y in(2024,2025,2026)}), r["nav"] if kind=="live" and per=="all" and cost==1 else None
if __name__=="__main__":
    J=[("live",x,None,p,c) for x in F for p in PER for c in (1.,2.)]
    J+=[("similar",x,m,p,1.) for x in (1,.8,.75,.67,.6,.5) for m in MEMBERS for p in PER]
    J+=[("calm",1,m,p,c) for m in MEMBERS for p in PER for c in (1.,2.)]
    with Pool(9) as p: R=p.map(f,J,chunksize=5)
    d=pd.DataFrame([a for a,_ in R]); d.to_csv("output/arena/cash_levels.csv",index=False)
    pd.set_option("display.width",220)
    g=d.groupby(["cost","kind","per","stocks"]).median(numeric_only=True).round(3)
    print(g.to_string())
    n=next(n for a,n in R if n is not None and a["stocks"]==1); r=n.pct_change().dropna()
    print("simple check: f*live + (1-f)*4.2% cash, rebalanced daily")
    for x in F:
        v=(1+x*r+(1-x)*.042/252).cumprod(); yrs=(n.index[-1]-n.index[0]).days/365.25
        print(x, round(v.iloc[-1]**(1/yrs)-1,3), round((v/v.cummax()-1).min(),3), [round(q,2) for q in ratios(v)])
    a,n=next((a,n) for a,n in R if n is not None and a["stocks"]==1)
    dd=n/n.cummax()-1; print("worst fall of live:",n[:dd.idxmin()].idxmax().date(),dd.idxmin().date())
