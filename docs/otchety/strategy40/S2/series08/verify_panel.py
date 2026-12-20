"""Reconstruct prior purchases and the eligibility snapshot independently by stock."""
from math import fsum
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from series07.verify_final import flow_check
from .verify_dynamic import reconstruct


def verify(p,sig,decision,keys='ABCTUX',prepare=None):
    def end(k,d,a):
        if k=='X':
            return d+4
        if not a['q'] or k in 'UV':
            return d+8
        return d+int(a['sell'])//54
    entries=reconstruct(p,sig,None,end,[(k,'T',0.) for k in 'ABC'],keys)
    def snapshot(b,cfg):
        p.due={}
        if prepare is not None:
            prepare(p,b,cfg)
        for k,r in b.items():
            first=r['day'].astype(np.int64)*54+r['buy']
            stop=r['day'].astype(np.int64)*54+r['sell']
            for a in r:
                if not a['q']:
                    assert a['owners']==0
                    continue
                d,j=int(a['day']),int(a['j'])
                boundary=(d+4)*54+8
                active=r[(first<boundary)&(stop>=boundary)&(r['q']>0)]
                assert a['owners']==sum(2**int(v) for v in active['j'])
                keep=False
                if k!='X' and a['nday']==-1:
                    keep=decision(p,k,d,j,active,a,cfg)
                p.due[k,p.first+d,j]=440 if keep else 224
    p.snapshot=snapshot
    p.expected=lambda k,i,j,*args:p.due[k,i,j]
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            flow_check(p,b[k],b['U'],v[k]['fixed'],cfg)
            reduced=[0,0]
            r=b[k]
            for a in b['T'][b['T']['due']==440]:
                diff=r[(r['day']==a['day'])&(r['j']==a['j'])&(r['due']==224)]
                reduced[int(a['day']>=p.split)]+=len(diff)
            assert v[k]['reduced']==reduced
    p.prove_pairs=prove
    return entries


def verify369(p,sig):
    def close(t,j):
        prices=p.close[p.first+t,j]
        m=np.flatnonzero(np.isfinite(prices))
        return prices[m[-1]] if len(m) else np.nan
    def decision(p,k,d,j,active,a,cfg):
        if k=='A':
            group=next((set(g.split()) for g in SECTORS if NAMES[j] in g.split()),set())
            declines=[v['o']>close(d+3,v['j']) for v in active if NAMES[v['j']] in group]
            return len(declines)<2 or not all(declines)
        def basket(i,t):
            return fsum(close(t,z)/close(i,z)-1 for z in range(17) if z!=j)/16
        if k=='B':
            return not (basket(d+1,d+2)<0 and basket(d+2,d+3)<0)
        if k=='C':
            other=basket(d,d+3)
            return not (close(d+3,j)/close(d,j)-1<=other<0)
        return True
    return verify(p,sig,decision)
