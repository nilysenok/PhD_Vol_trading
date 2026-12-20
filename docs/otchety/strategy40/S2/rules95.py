"""Balanced block orientation under the same benchmark calendar."""
from dataclasses import replace
import numpy as np
from book import Rule,execute,shock
from k12dev import past
from rules62 import placebo
from performance import holm
GROUPS=[]
PAIRS=list(zip('ABC','XYZ',[0.]*3))


def rules(p):
    ref,c=p.open[:,:,1],p.close[:,:,2]
    full=p.present[:,:,1:3].all(2)&np.isfinite(p.market[:,1:3,0]).all(1)[:,None]
    x,s,e=shock(ref,np.where(full,c,np.nan))
    m=np.log(p.market[:,2,3]/p.market[:,1,0])[:,None]
    r=x-m
    t=past(r,60,120,mad=True)
    ok=(s>0)&(t>0)
    rel=r < -2*t
    out={}
    for (a,b,_),mask in zip(PAIRS,(rel,rel&e,e&(m>0))):
        out[a]=Rule(ref,x,s,ok&mask,ok&mask,np.full_like(x,np.inf),c,3,9)
        out[b]=replace(out[a],side=0)
    return out


def draws(n,split):
    rng=np.random.default_rng(9501)
    result=[]
    base=[]
    for days in (split,n-split):
        blocks=(days+20)//21
        base.append(np.where(np.arange(blocks)<(blocks+1)//2,1,-1))
        result.append(np.empty((20000,blocks),dtype=np.int64))
    for ix in range(20000):
        for v,w in zip(base,result):
            w[ix]=rng.permutation(v)
    return result


def trade(p,r,cfg):
    if not hasattr(p,'draws'):
        p.draws=draws(len(p.days),p.split)
    rows,changed={},{}
    seq=np.concatenate([np.repeat(a[0],21)[:z] for a,z in zip(p.draws,(p.split,len(p.days)-p.split))])
    for a,b,_ in PAIRS:
        rows[a]=execute(p,r[a],cfg)
        rows[b]=placebo(rows[a],seq)
        changed[a]=seq[:,None]<0
    return rows,changed


def distribution(p,books):
    details={}
    for k in 'ABC':
        daily=np.zeros(len(p.days),dtype=np.int64)
        np.add.at(daily,books[k]['day'],books[k]['gross'])
        pv=[]
        for draws,x in zip(p.draws,np.split(daily,[p.split])):
            total=np.add.reduceat(x,np.arange(0,len(x),21))
            pv.append((1+(draws@total>=x.sum()).sum())/20001)
        details[k]=dict(p=pv)
    for k,h in zip('ABC',holm([max(v['p']) for v in details.values()])):
        details[k]['adjusted']=h
    return details
