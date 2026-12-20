"""Reconstruct sale dates, quantities and paired attribution independently."""
import numpy as np
from .verify_wait import base,protect


def compare(p,x,y,r):
    totals=np.zeros((4,2),np.int64)
    for a,b in zip(x,y):
        for name in ('day','j','buy','limit','guard','posted','o','q','debit','status'):
            assert a[name]==b[name]
        half=int(a['day']>=p.split)
        change=int(a['sell']!=b['sell'])
        profit=int(a['net']-b['net'])
        assert change or profit==0
        totals[0,half]+=change
        totals[1,half]+=profit
        if not (a['over_in'] or b['over_in'] or a['over_out'] or b['over_out']):
            totals[2,half]+=change
            totals[3,half]+=profit
    for field,t,denom in zip(('changes','profit','clean_n','clean'),totals,(1,100,1,100)):
        assert np.array_equal(r[field],t/denom)


def verify(p,sig,expected,keys='ABCDU',chain=''):
    src=base(p)
    p.signal_slot=src[1]
    entry=protect(p,sig,src,keys,lambda *args:(46,True),{})
    p.expected=expected
    def prove(b,v,cfg):
        for k,r in b.items():
            assert v[k]['later']==sum(r['sell']>r['due'])
            if k!='D':
                compare(p,r,b['U'],v[k])
        for k,ref in zip(chain[1:],chain):
            compare(p,b[k],b[ref],v[k]['step'])
        for k in 'ABC':
            net=np.zeros(2)
            n=[0,0]
            for a,u in zip(b[k],b['U']):
                if not a['q']:
                    continue
                i=p.first+a['day']
                j=int(a['day']>=p.split)
                ref=p.market[i,a['buy'],0]
                x,y=[p.market[i+w['sell']//54,w['sell']%54,0] for w in (a,u)]
                if np.isfinite(ref+x+y):
                    n[j]+=1
                    net[j]+=(a['net']-u['net']-a['debit']*(x-y)/ref)/100
            assert np.allclose(v[k]['equal'],net,rtol=0,atol=1.e-6) and n==v[k]['paired']
    p.prove_pairs=prove
    return entry


def verify311(p,sig):
    def expected(k,i,j,o,q,money,cfg,limit):
        return 54+{'A':2,'B':8,'C':46}[k] if k in 'ABC' else limit
    return verify(p,sig,expected,chain='ABCU')
