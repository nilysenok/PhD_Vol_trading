import hashlib
import numpy as np
from panel70 import demand,o
import rules87
import peer87


def plan(f,opening):
    rights = {key:f.seat.copy() for key in ('A','B','C','A2','B2','C2')}
    flags = np.zeros((3,len(f.ds),17),int)
    for t in np.flatnonzero(f.reset&f.row):
        old = f.seat[t-1]
        new = f.seat[t]
        passing = f.on[t-1]
        sell = old&~new&passing&f.passed[t-1]
        buy = ~old&new&passing
        pairs = list(zip(np.where(sell)[0],np.where(buy)[0]))
        if not pairs:
            continue
        prices = np.full((64,17),np.nan)
        opens = prices.copy()
        for j in np.flatnonzero(sell|buy):
            rows = np.flatnonzero(f.fresh[:t,j])[-64:]
            if len(rows)==64:
                prices[:,j] = f.close[rows,j]
                opens[:,j] = opening[rows,j]
        args = pairs,prices,opens,f.hh[t-1],int(np.count_nonzero(old!=new))
        a,b = rules87.chosen(*args),peer87.chosen(*args)
        placebo = sorted(pairs,key=lambda v:hashlib.sha256(f'{t}-{v[0]}-{v[1]}'.encode()).digest())
        for p,k in enumerate('ABC'):
            demand(sorted(a[k])==sorted(b[k]),'policy '+k)
            for i,j in pairs:
                flags[p,t,i] = j+1
            for suffix,sub in (('',a[k]),('2',placebo[:len(a[k])])):
                right = rights[k+suffix]
                for i,j in sub:
                    if not suffix:
                        flags[p,t,i] *= -1
                    right[f.start==t,i] = True
                    right[f.start==t,j] = False
                demand(right[t].sum()==new.sum(),'count')
    for key in 'ABC':
        rights[key+'1'] = rights[key]
        rights[key+'0'] = f.seat
    return rights,flags


def ranks(n,f):
    price = np.full_like(f.close,np.nan)
    for j,k in enumerate(o.T):
        b = f.m.bars['D'][k]
        price[b.cal,j] = b.o
    return plan(f,price)
