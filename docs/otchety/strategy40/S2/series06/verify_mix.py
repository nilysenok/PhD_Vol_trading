"""Reconstruct calendar priorities, nonoverlapping mandates and signed differences."""
from statistics import median
import numpy as np
from series05.verify_loss import hits
from series04.verify import reserve
from .verify_day import clock_rows,install_proof


def sources(p):
    z,s,u=hits(p)
    signal=u
    prev=tuple(np.roll(v,1,0) for v in (p.close[:,:,45],z,s))
    a=np.zeros_like(u,int)
    vals=[np.full_like(z,np.nan) for _ in range(3)]
    p.late_hit=np.zeros_like(u)
    for h,y,sc,cases in clock_rows(p):
        new=(a==0)&cases[0]
        a[new]=h+3
        for r,v in zip(vals,[p.open[:,:,h],y,sc['A']]):
            r[new]=v[new]
        if h>=28:
            p.late_hit|=cases[0]
    day=reserve(p,a>0,4)
    return {1:(signal,np.full(a.shape,2),prev),2:(day,a,vals)}


def merged(p,early,late):
    selected=np.zeros_like(early,int)
    for j in range(17):
        free=p.first
        for i in np.flatnonzero(early[:,j]|late[:,j]):
            if i>=free and i+4<len(early):
                selected[i,j]=1 if early[i,j] else 2
                free=i+5
    return selected


def check(p,sig,src,choices,due=None,releases=None):
    entry={}
    for k,index in choices.items():
        first=p.first
        expected=np.full(index.shape,2)
        for t,(_,slots,vals) in src.items():
            selected=index==t
            expected[selected]=slots[selected]
        entry[k]=expected[first:]
        active=index>0
        assert np.array_equal(index[first:],sig[k+'origin'])
        anchor=due[k] if due is not None else np.full(active.shape,224)
        assert np.array_equal(sig[k+'anchor'],anchor[first:])
        end=anchor//54+np.arange(len(index))[:,None]-first if releases is None else releases[k]
        assert np.array_equal(sig[k+'release'],np.where(active,end,-1)[first:])
        for j in range(17):
            dates=np.flatnonzero(active[:,j])
            assert (end[dates[:-1],j]+first<dates[1:]).all()
        for field in ('signal','accept'):
            assert np.array_equal(sig[k+field],active[first:])
        for n,field in enumerate(('reference','shock','scale')):
            value=np.full(index.shape,np.nan)
            for i,j in zip(*np.where(active)):
                value[i,j]=src[index[i,j]][2][n][i,j]
            assert np.allclose(sig[k+field],value[first:],atol=1.e-12,rtol=0,equal_nan=True)
        assert (sig[k+'weight']==1).all() and np.isposinf(sig[k+'target']).all()
    install_proof(p)
    prior=p.proof
    def proof(key,book,report):
        prior(key,book,report)
        for r in book:
            idx=r['day'],r['j']
            assert r['origin']==sig[key+'origin'][idx] and r['release']==sig[key+'release'][idx]
            assert r['sell']<0 or r['day']+r['sell']//54<=r['release']
        for flag in range(1,5):
            vals=[int(r['net']) for r in book if r['q']>0 and r['origin']==flag]
            assert len(vals)==report['counts'][flag-1] and sum(vals)/100==report['pieces'][flag-1]
    p.proof=proof
    return entry


def verify292(p,sig):
    src=sources(p)
    d,t=src[1][0],src[2][0]
    good=d.copy()
    valid=d.copy()
    for i,j in zip(*np.where(d)):
        v=[p.low[h,j,2]*p.volume[h,j,2] for h in range(i-40,i) if p.present[h,j,2] and p.present[h,j,53]]
        good[i,j]=len(v)>=20 and median(v[-20:])*17>=100_000_000
        valid[i,j]=not p.late_hit[i-1,j]
    choices=dict(A=merged(p,d,t),B=merged(p,good,t),C=merged(p,valid,t),D=d,T=2*t)
    return check(p,sig,src,choices)
