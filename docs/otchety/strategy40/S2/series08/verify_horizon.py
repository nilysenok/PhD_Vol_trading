"""Rebuild N with independent prices, and check full-period and split accounting."""
import numpy as np
from series07.verify_final import verify332
from series07.verify_sales import compare
from series03.verify_orders import up
from series04.verify import reserve


def earliest_net(book,split):
    result=0
    for a in book[book['day']<split]:
        result+=int(a['net'])-sum(a['future_net'][split-int(a['day'])-1:])
    return result


def verify(p,sig,decision):
    entry=verify332(p,sig)
    old=p.prove_pairs
    dates=reserve(p,up(p)[2],5)
    def expected(k,i,j,o,q,cost,cfg,limit):
        if k=='U':
            return 440
        if k in 'TX':
            return 224
        found=np.flatnonzero(dates[i:i+4,j])
        offset=int(found[0]) if len(found) else None
        return decision(p,k,i,j,offset,o,q,cost,cfg)
    p.expected=expected
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            x,y=b[k],b['X']
            first=earliest_net(x,p.split)-earliest_net(y,p.split)
            assert v[k]['frequent']==[first/100,(sum(x['net'])-sum(y['net'])-first)/100]
            if k!='A':
                compare(p,b[k],b['A'],v[k]['versus_a'])
    p.prove_pairs=prove
    return entry


def verify338(p,sig):
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        nights=8
        if lag is not None:
            nights=4
            morning=i+lag+1
            g,f=p.close[morning,j,:2]
            if k=='B' and g>f:
                nights=lag+5
            if k=='C' and (not np.isfinite(f) or f<p.close[morning-1,j,45]):
                nights=lag+1
        return 54*nights+8
    return verify(p,sig,decision)


def verify339(p,sig):
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        nights=4 if lag is not None or k=='A' else 5
        slot=8 if lag is not None else 2 if k=='B' else 46
        return nights*54+slot
    entry=verify(p,sig,decision)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k,r in [('A','T'),('B','A'),('C','B')]:
            compare(p,b[k],b[r],v[k]['step'])
        for name,val in [('without',False),('observed',True)]:
            x,y=b['U'],b['C']
            m=(x['nday']!=-1)==val
            compare(p,x[m],y[m],v['U'][name])
    p.prove_pairs=prove
    return entry
