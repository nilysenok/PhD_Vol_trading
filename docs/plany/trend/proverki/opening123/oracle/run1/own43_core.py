"""Independent S4x+overlap phase simulator, reused own P38/P122 base.
No production signal/selection/execution/metric imports.
"""
import numpy as np
import pandas as pd
TICKERS=['AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR']

def own_overlap(high,low,w):
    out=np.full(len(high),np.nan);steps=np.full(len(high),np.nan)
    for i in range(1,len(high)):
        intersection=max(0.,min(high[i-1],high[i])-max(low[i-1],low[i]))
        enclosing=max(high[i-1],high[i])-min(low[i-1],low[i])
        steps[i]=intersection/enclosing if enclosing else 1.
    for i in range(w,len(high)):out[i]=sum(steps[i-w+1:i+1])/w
    return out

def positions(mk, window=20, level=.50):
    # Independent strategy, no production signal/selection/execution functions.
    states={}; mults={}; keys={}; ret={}
    idays,ic=mk.ref['idx']; sma=pd.Series(ic).rolling(100).mean().values
    good=ic>sma
    for t in TICKERS:
        b=mk.bars['H4'][t]; h=mk.bars['H1'][t]; db=mk.bars['D'][t]
        tr=np.r_[b.h[0]-b.l[0],np.maximum(b.h[1:]-b.l[1:],np.maximum(abs(b.h[1:]-b.c[:-1]),abs(b.l[1:]-b.c[:-1])))]
        atr=pd.Series(tr).rolling(40).mean().values
        up=np.zeros(len(b.c),bool); upper=(b.h[40]+b.l[40])/2+3*atr[40]; lower=(b.h[40]+b.l[40])/2-3*atr[40]
        on=b.c[40]>upper; up[40]=on
        for i in range(41,len(b.c)):
            u=(b.h[i]+b.l[i])/2+3*atr[i]; l=(b.h[i]+b.l[i])/2-3*atr[i]
            if u<upper or b.c[i-1]>upper:upper=u
            if l>lower or b.c[i-1]<lower:lower=l
            on=not(b.c[i]<lower) if on else b.c[i]>upper
            up[i]=on
        hi=pd.Series(h.h).rolling(50).max().shift().values; lo=pd.Series(h.l).rolling(50).min().shift().values
        hs=np.zeros(len(h.c),bool); on=False
        for i in range(len(h.c)):
            on=not(h.c[i]<lo[i]) if on else h.c[i]>hi[i]; hs[i]=on
        in_day=np.arange(len(h.c))-np.searchsorted(h.day,h.day)
        ends=np.r_[np.flatnonzero(in_day%4==0)[1:]-1,len(h.c)-1]
        ch=hs[ends]
        ii=np.searchsorted(idays,b.day)-1; flag=np.where(ii>=0,good[np.maximum(ii,0)],False)
        # Hard mf is absent on this soft-entry base (mf=()).
        comb=np.zeros(len(b.c),bool); mul=np.ones(len(b.c)); on=False; weight=1.
        for i in range(len(b.c)):
            new=bool(up[i] or ch[i]) if on else bool(up[i] and ch[i])
            if new and not on:weight=1. if flag[i] else .5
            on=new; comb[i]=on; mul[i]=weight
        # Quality is decided ONCE per original phase from previous own D close.
        values=own_overlap(db.h,db.l,window); filtered=np.zeros(len(comb),bool)
        admit=False
        for i in range(len(comb)):
            if comb[i] and (i==0 or not comb[i-1]):
                k=np.searchsorted(db.days,b.day[i],side='left')-1
                admit=k>=0 and np.isfinite(values[k]) and values[k]<=level
            filtered[i]=comb[i] and admit
        states[t]=filtered; mults[t]=mul
        keys[t]=b.day.astype(int)*64+np.arange(len(b.c))-np.searchsorted(b.day,b.day)
        ret[t]=np.r_[np.nan,(db.c[1:]+(0. if db.div is None else db.div[1:]))/db.c[:-1]-1]
    grid=np.unique(np.concatenate(list(keys.values()))); gd=(grid//64).astype('datetime64[D]')
    months=gd.astype('datetime64[M]'); first={}
    for d in mk.cal['D']:first.setdefault(d.astype('datetime64[M]'),d)
    selection={}
    rdays=mk.rate.index.values.astype('datetime64[D]'); accum=np.cumsum(np.log1p(mk.rate.values/365))
    for month,f in first.items():
        near=np.full(17,np.nan); momentum=np.full(17,np.nan); passes=np.zeros(17,bool)
        for j,t in enumerate(TICKERS):
            db=mk.bars['D'][t]; i=np.searchsorted(db.days,f)-1
            if i>=125:near[j]=db.c[i]/max(db.c[i-125:i+1])
            if i>=63:
                momentum[j]=np.log(db.c[i]/db.c[i-63])
                a,z=np.searchsorted(rdays,[db.days[i-63],db.days[i]])
                threshold=np.expm1(accum[z]-accum[a])
                passes[j]=db.c[i]/db.c[i-63]-1>threshold

        valid=np.isfinite(near)&np.isfinite(momentum); score=np.full(17,-np.inf)
        ids=np.flatnonzero(valid)
        for j in ids:
            score[j]=sum((sum(x[ids]<x[j])+(sum(x[ids]==x[j])-1)/2)/(len(ids)-1) if len(ids)>1 else 1. for x in (near,momentum))/2
        selection[month]=(np.argsort(-score,kind='stable')[np.isfinite(score[np.argsort(-score,kind='stable')])][:3],passes)
    pos=np.zeros((len(grid),17)); idx={t:np.searchsorted(keys[t],grid,side='right')-1 for t in TICKERS}
    for i,month in enumerate(months):
        order,ok=selection[month]; held=[]
        for j in order:
            t=TICKERS[j]; k=idx[t][i]
            if k>=0 and ok[j] and states[t][k]:held.append(j)
        for j in held:pos[i,j]=min(17/len(held),8.5)*mults[TICKERS[j]][idx[TICKERS[j]][i]]
    return pos

def keys_of(b):
    return b.day.astype(int)*64+np.arange(len(b.c))-np.searchsorted(b.day,b.day)

def reconstruct(mk,tf,pos):
    """Independent close/next/E/M from state weights on the union grid."""
    keys={t:keys_of(mk.bars[tf][t]) for t in TICKERS}
    grid=np.unique(np.concatenate(list(keys.values())));dates=mk.cal[tf]
    P=np.zeros((len(dates),17));G=P.copy();Gn=P.copy();C=P.copy();E=P.copy()
    M=np.zeros(P.shape,bool)
    if pos.shape!=(len(grid),17):raise ValueError('state grid shape mismatch')
    if not np.isfinite(pos).all() or (pos<0).any():raise ValueError('invalid long weights')
    leverage=float(np.max(np.sum(abs(pos),axis=1))/17)
    if leverage>1+1e-9:raise ValueError('leverage')
    for j,t in enumerate(TICKERS):
        b=mk.bars[tf][t];s=pos[np.searchsorted(grid,keys[t]),j]
        p=np.r_[0,s[:-1]];pp=np.r_[0,0,s[:-2]]
        c=b.c if b.rc is None else b.rc;o=b.o if b.ro is None else b.ro
        lr=np.r_[0,np.log(c[1:]/c[:-1])];gap=np.r_[0,np.log(o[1:]/c[:-1])]
        gross=p*lr;gn=pp*gap+p*np.log(c/o)
        if b.div is not None:
            gross+=p*np.log1p(b.div/c);gn+=pp*np.log1p(b.div/o)
        cost=.0005*abs(p-np.r_[0,p[:-1]])
        ent=np.r_[0,((p[1:]>0)&(p[:-1]==0))*p[1:]]
        for k,d in enumerate(b.days):
            mask=b.day==d;ix=np.searchsorted(dates,d)
            P[ix,j]=np.mean(p[mask]);G[ix,j]=sum(gross[mask])
            Gn[ix,j]=sum(gn[mask]);C[ix,j]=sum(cost[mask]);E[ix,j]=sum(ent[mask]);M[ix,j]=True
    return {'dates':dates,'P':P,'G':G,'Gn':Gn,'C':C,'E':E,'M':M,
            'weights':pos/17,'grid':grid,'leverage_max':leverage}

