"""K771. Conditional three-way interactions with fixed two-way margins."""
from math import factorial,prod
import numpy as np
import pandas as pd
from . import markets573 as markets
from .queue759 import UNIT as U,BROKEN,even
from .queue762 import NA,price_grid
from . import bv558 as a,parts522 as q

NAMES=[k+str(j) for k in 'aipfr' for j in range(10)]+['shock','relative','lead']
KEYS='adt'
POS=[50,51,52]
FACT=[factorial(i) for i in range(51)]
SIGN=(-1,1,1,-1,1,-1,-1,1)


def fibre(n):
    total=sum(n)
    left=min(x for x,s in zip(n,SIGN) if s>0)
    right=min(x for x,s in zip(n,SIGN) if s<0)
    if left+right==0:
        return [*n,0,0]
    den=num=0
    for t in range(-left,right+1):
        w=FACT[total]//prod(FACT[x+s*t] for x,s in zip(n,SIGN))
        den+=w
        num-=t*w
    return [*n,left+right,even(U*num,total*den)]


def table(c,b,a,mask):
    return fibre(np.bincount((4*c+2*b+a)[mask],minlength=8).tolist())


def statistics(c,b,a,i,p,valid):
    triples=valid[:-2]&valid[1:-1]&valid[2:]
    x,y,z=[table(c,b,k,valid) for k in (a,i,p)]
    f=table(c[:-2],b[1:-1],i[2:],triples)
    r=table(c[2:],b[1:-1],i[:-2],triples)
    diff=y[-1]-z[-1] if y[-2] and z[-2] else 0
    lead=f[-1]-r[-1] if f[-2] and r[-2] else 0
    return x+y+z+f+r+[x[-1],diff,lead]


def external(end):
    if end not in ('2016-12-31','2018-12-31'):
        raise ValueError('scope')
    refs=pd.read_csv(markets.OUT/'sources.csv').set_index(['end','instrument'],verify_integrity=True)
    data=[]
    for name in markets.NAMES:
        rec=refs.loc[end,name]
        raw=markets.read(name,end)
        g=markets.panel(raw,end)
        if (len(raw)!=rec.raw_rows or markets.raw_sha(raw)!=rec.sha256_normalized or
                markets.digest(g)!=rec.grid_sha256):
            raise ValueError('S16')
        data.append(g)
    return data


def daily(day,cube,own):
    rows=np.zeros((len(own),53),dtype='<i8')
    if day==BROKEN:
        return rows
    common=np.isfinite(cube).all(0)
    valid=common[1:]&common[:-1]
    c,b,a=np.diff(cube,axis=1)*np.array([1,-1,-1])[:,None]>0
    seen=own!=NA
    falls=(own<0)&seen
    count=seen.sum(0)-seen
    others=falls.sum(0)-falls
    for j in range(len(own)):
        good=valid&seen[j]&(count[j]>=9)
        rows[j]=statistics(c,b,a,falls[j],2*others[j]>count[j],good)
    return rows


def records(panel,inputs,data):
    days,ind=np.unique(panel.date.to_numpy('datetime64[D]'),return_inverse=True)
    own=np.full((len(days),17,50),NA,dtype='<i8')
    who=np.full(len(panel),-1)
    for j,(name,g) in enumerate(panel.groupby('ticker',sort=True)):
        bars=inputs[name]
        ref=g.set_index('date')
        base=a.rebuild(bars)
        if not ref.index.equals(base.index) or q.different(base.rv,ref.rv).any():
            raise ValueError('RV')
        dates,z,_=price_grid(bars)
        d=ref.index.to_numpy('datetime64[D]')
        ix=dates.searchsorted(d)
        assert np.array_equal(dates[ix],d)
        own[ind[g.index],j]=z[ix]
        who[g.index]=j
    assert (who>=0).all()
    cubes=np.stack([g.reindex(pd.DatetimeIndex(days)).to_numpy() for g in data],axis=1)
    all_rows=np.stack([daily(d,grid,u) for d,grid,u in zip(days,cubes,own)])
    return all_rows[ind,who]


def query(panel,rows,s):
    out=np.zeros((len(s),17,len(NAMES)),dtype='<i8')
    for j,(name,g) in enumerate(panel.groupby('ticker',sort=True)):
        d=g.date.to_numpy('datetime64[D]')
        idx=d.searchsorted(s)-1
        keep=idx>=0
        assert (d[idx[keep]]<s[keep]).all()
        out[keep,j]=rows[g.index[idx[keep]]]
    return out
