"""Match actual fills on both clocks and reconstruct the path partitions."""
import numpy as np
from series07.verify_final import flow_check
from series08.verify_horizon import earliest_net
from .verify_prices import basis,assignment,usual,prepare


def partition(p,x,y):
    records=lambda z:{(a['day'],a['j']):a for a in z if a['q']}
    a,b=records(x),records(y)
    z=np.zeros((2,6,2),np.int64)
    for key in a.keys()|b.keys():
        r,s=a.get(key),b.get(key)
        d,j=key
        t=z[int(d>=p.split)]
        if r is None:
            t[3]+=[1,s['net']]
            continue
        if s is None:
            t[0]+=[1,r['net']]
        else:
            t[1+int(r['buy']==s['buy'])]+=[1,r['net']-s['net']]
        last=min(int(r['sell']),51)
        hit=(p.close[p.first+d,j,int(r['buy']):last]>=r['center']).any()
        t[4+int(hit)]+=[1,r['net']]
    return z/[1,100]


def validate(p,sig,events):
    clocks={k:assignment(p,fn) for k,fn in events.items()}
    clocks['W']=usual(p)
    entries=prepare(p,sig,clocks,lambda p,k,i,j,b,t,cfg:b+6)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k,r in b.items():
            first=clocks['T'][p.first+r['day'],r['j']]
            assert np.array_equal(r['initial'],np.zeros(len(r)) if k=='W' else first)
            if k=='W':
                continue
            assert np.array_equal(partition(p,r,b['T']),v[k]['composition'])
            if k=='T':
                continue
            for key in 'TW':
                t=v[k][key]
                flow_check(p,r,b[key],t,cfg)
                pre=earliest_net(r,p.split)-earliest_net(b[key],p.split)
                assert [pre/100,(r['net'].sum()-b[key]['net'].sum()-pre)/100]==t['cash']
    p.prove_pairs=prove
    return entries


def eligibility(p,h,k):
    lo,mid,hi,o,c=basis(p,h)
    use=np.isfinite(p.close[:,:,h-9:h]).all(2)&(99*o>100*c)
    if k=='A':
        return use&(hi>=o)&(lo<=o)&(mid>=200*(hi-lo))&(lo>c)
    if k=='B':
        history=p.close[:,:,h-9:h-3]
        return use&(history[:,:,:5]>history[:,:,5:]).all(2)&(lo>c)&(mid>=o)
    if k=='C':
        return use&(hi>=o)&(lo+hi<=2*o)&(99*lo>100*c)&(c<lo)
    return use


def verify379(p,sig):
    return validate(p,sig,{k:lambda p,h,k=k:eligibility(p,h,k) for k in 'ABCT'})
