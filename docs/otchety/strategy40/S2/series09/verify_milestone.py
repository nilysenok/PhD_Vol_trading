"""Replay the eligible event independently from the first executed purchase onward."""
import numpy as np
from .verify_prices import assignment,standard,prepare,paired,movement,earliest_net


def verify(p,sig,decision,keys='ABCTF',fallback=None):
    h=assignment(p,standard)
    entries=prepare(p,sig,dict.fromkeys(keys,h),None)
    old=p.prove_pairs
    active={}
    def attempted(k,i,j,o,q,cfg):
        b=int(h[i,j])+cfg.delay
        levels=sorted(p.close[i,j,h[i,j]-9:h[i,j]-3])
        band=levels[0],(levels[2]+levels[3])/2,levels[-1]
        t=decision(p,k,i,j,b,o,q,cfg,band)
        active[k,i,j]=t
        if fallback:
            due=fallback(p,k,i,j,b,t,cfg)
        elif k=='F':
            due=51+cfg.delay
        else:
            due=0 if t<0 else t+1+cfg.delay
        if due:
            p.quick=due-cfg.delay
        return due>0
    p.attempted=attempted
    def check(b,v,cfg):
        old(b,v,cfg)
        for k,r in b.items():
            for a in r:
                idx=k,p.first+a['day'],a['j']
                assert a['trigger']==(active.pop(idx) if a['q'] else -1)
            if k in 'ABCT':
                x=r.copy()
                x['hit']=x['trigger']
                assert np.array_equal(v[k]['path'],movement(p,x,cfg))
            if k in 'ABC':
                paired(p,r,b['T'],v[k])
                paired(p,r,b['F'],v[k]['fixed'])
                early=earliest_net(r,p.split)-earliest_net(b['F'],p.split)
                total=r['net'].sum()-b['F']['net'].sum()
                assert [early/100,(total-early)/100]==v[k]['cash']
        assert not active
    p.prove_pairs=check
    return entries


def verify388(p,sig):
    def event(p,k,i,j,b,o,q,cfg,band):
        lo,mid,hi=band
        if k=='F':
            return -1
        inside=False
        for t in range(b,51):
            c=p.close[i,j,t]
            if ((k=='A' and c>=lo) or (k=='B' and c>hi) or
                (k=='T' and c>=mid) or (k=='C' and inside and lo<=c<=hi)):
                return t
            inside=lo<=c<=hi
        return -1
    return verify(p,sig,event)
