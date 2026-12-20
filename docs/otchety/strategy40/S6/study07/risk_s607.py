"""Simultaneous drawdowns and a common ex-post exposure. No resimulation."""
from itertools import combinations
from math import fsum
import numpy as np
import pandas as pd
from coverage_s607 import NAMES,PAIRS,EXTRA,require


def scale(a,b):
    require(a>=0 and b>=0,"exposure")
    if min(a,b)==0:
        return None,None
    return min(a,b)/a,min(a,b)/b


def underwater(returns):
    curve=np.cumsum(returns)
    return curve-np.maximum.accumulate(np.r_[0.,curve])[1:]


def shared(primary,ranked):
    data=primary["D"]
    totals=data.groupby(["i","d"])[["net","xs","exp"]].agg(fsum)/17
    days=sorted(data.d.unique())
    marks=ranked.set_index(["path","part"])
    joint=[]
    matched=[]
    for part in ("R","R1","R2"):
        cols=[d for d in days if part=="R" or (d<"2019")== (part=="R1")]
        require(len(cols)>0,"financial horizon")
        series={}
        risk={}
        for i,k in enumerate(NAMES):
            series[k]=s=totals.loc[i].loc[cols]
            require(len(s)==len(cols) and abs(fsum(s.net)-marks.loc[(k,part),"net"])<=2e-12
                    and abs(fsum(s["xs"])-marks.loc[(k,part),"xs"])<=2e-12,"daily bridge")
            risk[k]=underwater(s.net.to_numpy())
        for i,j in combinations(range(len(NAMES)),2):
            x,y=risk[NAMES[i]],risk[NAMES[j]]
            both=(x<0)&(y<0)
            joint.append(dict(i=i,j=j,part=part,dates=len(cols),below_i=int((x<0).sum()),
                    below_j=int((y<0).sum()),joint=int(both.sum()),deepest_both=float(np.maximum(x,y).min()),
                    loss_i=float(x.min()),loss_j=float(y.min())))
        for a,b in PAIRS+EXTRA:
            l,r=series[a],series[b]
            x,y=fsum(l.exp)/len(cols),fsum(r.exp)/len(cols)
            u,v=scale(x,y)
            row=dict(a=a,control=b,part=part,dates=len(cols),exp_a=x,exp_b=y,scale_a=u,scale_b=v)
            for k in ("net","xs","K5"):
                left,right=marks.loc[(a,part),k],marks.loc[(b,part),k]
                row[k]=left*u-right*v if u is not None else None
            matched.append(row)
    require(len(joint)==900 and len(matched)==123,"risk grid")
    return dict(joint=pd.DataFrame(joint),scaled=pd.DataFrame(matched))


def trimmed(panel,ranks,rate,percent,part):
    """Deduct each selected net on its booked day, keeping the full calendar and exposure."""
    first="2019-01-01" if part=="R2" else "2015-01-01"
    last="2018-12-31" if part=="R1" else "2021-12-30"
    from cohorts_s607 import h
    axis=pd.DatetimeIndex(panel.den.unique()).sort_values()
    keep=axis[(axis>=first)&(axis<=last)]
    require(len(keep)>1 and panel[["den","ticker"]].drop_duplicates().shape[0]==len(axis)*17==len(panel),
            "financial horizon")
    delta=np.ones(len(axis))
    delta[1:]=np.diff(axis.values).astype("timedelta64[D]").astype(float)
    rr=rate.set_index("date").rate.reindex(axis).to_numpy()/365*delta
    require(np.isfinite(rr).all(),"rate")
    risk=pd.Series(rr,index=axis).reindex(keep).to_numpy()
    cols=panel.ticker.unique()
    days=panel[panel.den.isin(keep)].set_index(["den","ticker"]).sort_index()
    selected=ranks[ranks.part==part]
    top=selected.loc[selected["rank"]<=h(len(selected),percent)]
    require(len(top)==h(len(selected),percent),"rank accounting")
    prices=days.net.copy()
    if len(top):
        idx=pd.MultiIndex.from_frame(top[["day","ticker"]])
        require(idx.is_unique and idx.isin(prices.index).all(),"removal day")
        prices.loc[idx]=prices.loc[idx].to_numpy()-top.value.to_numpy()
    net=prices.unstack().reindex(columns=cols).to_numpy().sum(axis=1)/17
    exp=days.eksp.unstack().reindex(columns=cols).to_numpy().sum(axis=1)/17
    total=net+(1.-np.minimum(1.,exp))*risk
    sd=float(np.std(total,ddof=1))
    years=((pd.Timestamp(last)-pd.Timestamp(first)).days+1)/365.25
    ratio=float((total-risk).mean()*np.sqrt(len(keep)/years)/sd) if sd>1e-12 else 0.
    return dict(pct=percent,part=part,buys=len(selected),removed=len(top),
                net=fsum(net),after_rate=fsum(total-risk),sd=sd,sharpe=ratio)


def trims(data,rate,ranked):
    rows=[]
    for p in NAMES:
        panel=data["panels"][data["panels"].path==p]
        ranks=data["ranks"][data["ranks"].path==p]
        for part in ("R","R1","R2"):
            for pct in (1,5,10):
                out=trimmed(panel,ranks,rate,pct,part)
                money=ranked[(ranked.path==p)&(ranked.part==part)]
                require(len(money)==1 and abs(out["net"]-money["K"+str(pct)].iat[0])<=2e-12,"rank bridge")
                rows.append(dict(path=p,**out))
    return pd.DataFrame(rows)
