"""Audit the entire executable sale window separately from the permission to extend."""
from statistics import median
import numpy as np
from .verify_horizon import verify


def window(p,sig,choose):
    partial=dict(sig)
    for k in 'ABCTU':
        assert np.all(sig[k+'anchor']==478)
        partial[k+'anchor']=np.full_like(sig[k+'anchor'],440)
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        if lag is not None:
            return 224
        if k=='U':
            return 440
        return choose(p,k,i,j,q,cfg)
    return verify(p,partial,decision,True)


def verify372(p,sig):
    def choose(p,k,i,j,q,cfg):
        def previous(slot):
            x=p.high if cfg.upper else p.low
            values=[p.volume[t,j,slot]*(x[t,j,slot] if k=='A' else 1)
                    for t in range(i-36,i+4) if np.isfinite(p.close[t,j,-1]+p.volume[t,j,slot])]
            return median(values[-20:]) if len(values)>=20 else None
        main=previous(8)
        if k=='A':
            early=previous(2+cfg.delay)
            if early is not None and (main is None or main<early):
                return 434
        else:
            other=previous(46+cfg.delay)
            if main is not None and other is not None and 100*q>main*cfg.participation:
                if k=='B' and other>main:
                    return 478
                if k=='C' and 100*q>other*cfg.participation:
                    return 424
        return 440
    return window(p,sig,choose)


def verify373(p,sig):
    from series07.verify_sales import compare
    from audit import amount,integer
    def choose(p,k,i,j,q,cfg):
        return 7*54+46 if k=='A' else 8*54+(1 if k=='B' else 46)
    entries=window(p,sig,choose)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k,r in zip('ABUC','TABU'):
            compare(p,b[k],b[r],v[k]['step'])
        terms=np.zeros((2,4))
        for a,x in zip(b['A'],b['B']):
            if x['due']!=433+cfg.delay:
                continue
            d,j,q=int(x['day']),x['j'],int(x['q'])
            prices=p.close[p.first+d+7,j]
            last=integer(amount(prices[np.isfinite(prices)][-1],q,0))
            cash=[]
            for row in (a,x):
                y=amount(row['x'],q,-cfg.bp)
                cash.append(integer(y)-integer(y/2000))
            terms[int(d>=p.split)]+=[1,(last-cash[0])/100,(cash[1]-last)/100,
                                    x['debit']*p.rf[d+8]/100]
        assert np.allclose(terms,v['B']['last'],atol=1.e-6,rtol=0)
    p.prove_pairs=prove
    return entries


def verify374(p,sig):
    from decimal import Decimal
    from series04.verify_path import sectors
    from series07.verify_final import protected_fill,flow_check
    from series07.verify_late import pressure
    group={j:set(g)-{j} for g in sectors() for j in g}
    hits=pressure(p,49,51)
    def mate(i,j):
        if hits[i,j] or not np.isfinite(p.close[i,j,49:51]).all():
            return -1
        z=lambda h:Decimal(str(p.close[i,h,50]))/Decimal(str(p.open[i,h,49]))
        low=sorted((z(h),h) for h in group.get(j,[]) if hits[i,h])
        return low[0][1] if low and low[0][0]<z(j) else -1
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        if k=='W':
            return 440
        if lag is not None:
            return 224
        if k=='U':
            return 440
        h=i+3
        if k=='B':
            return 440 if sum(hits[h,x] for x in range(17) if x!=j)<2 else 224
        other=mate(h,j)
        if other<0:
            return 224
        if k=='C':
            for t in range(h+1,i+8):
                if not np.isfinite(p.close[t,j,1]+p.close[t,other,1]):
                    continue
                def product(a,b):
                    return Decimal(str(p.close[t,a,1]))*Decimal(str(p.open[h,b,49]))
                if product(j,other)<=product(other,j):
                    return 54*(t-i)+8
        return 440
    entry=verify(p,sig,decision,True)
    schedule=np.zeros_like(sig['Wsignal'])
    for d in range(len(schedule)-8):
        for h,g in enumerate(sectors()):
            if d%12==3*h:
                schedule[d,list(g)]=True
    entry['W']=np.where(schedule,25,2)
    assert np.array_equal(schedule,sig['Wsignal'])
    assert np.array_equal(schedule&np.isfinite(p.close[p.first:,:,24]),sig['Waccept'])
    assert all(np.isnan(sig['W'+name]).all() for name in ('reference','scale','shock'))
    assert np.isposinf(sig['Wtarget']).all() and (sig['Wweight']==1).all() and (sig['Wanchor']==440).all()
    prior=p.submitted
    p.submitted=lambda row,k,*args:protected_fill(row,k,*args,p) if k=='W' else prior(row,k,*args)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            flow_check(p,b[k],b['W'],v[k]['ordinary'],cfg)
            if k=='B':
                continue
            net=np.zeros((2,2))
            for x,t in zip(b[k],b['T']):
                if x['due']==t['due']:
                    continue
                d=int(x['day'])
                i=p.first+d
                j=mate(i+3,x['j'])
                def change(r):
                    h,m=divmod(int(r['sell']),54)
                    return p.open[i+h,j,m]/p.open[i,j,x['buy']]-1
                diff=change(x)-change(t)
                if np.isfinite(diff):
                    net[int(d>=p.split)]+=[1,(x['net']-t['net']-x['debit']*diff)/100]
            assert np.allclose(v[k]['sector'],net,atol=1.e-6,rtol=0)
    p.prove_pairs=prove
    return entry
