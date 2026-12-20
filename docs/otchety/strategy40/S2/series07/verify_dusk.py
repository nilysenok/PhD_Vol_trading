

"""Independent evening decisions using the full ledger of executable slots."""
from fractions import Fraction
import numpy as np
from .verify_wait import base,protect,confirm


def verify304(p,sig):
    src=base(p)
    missing=set()
    def when(k,i,j,h):
        if k in 'DT':
            return h,True
        if k=='U':
            return 46,True
        prices=[]
        below=total=0
        start=Fraction(str(p.close[i,j,h-1]))
        for r in range(h,46):
            vol=p.volume[i,j,r]
            px=p.close[i,j,r]
            if not (vol>0 and np.isfinite(px)):
                missing.add((i,j))
                return 46,False
            prices.append(Fraction(str(px)))
            total+=int(vol)
            if prices[-1]<start:
                below+=int(vol)
        if k=='A':
            return 46,sum(prices)/len(prices)<start
        if k=='B':
            return 46,below>total-below
        a=prices[-1]
        return 46,a<start and min(prices)==a and 2*prices.count(a)<len(prices)
    entry=protect(p,sig,src,'ABCDTU',when,dict(A='U',B='U',C='U',T='D'))
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            assert len(missing)==v[k]['incomplete']
            confirm(p,b[k],b['T'],v[k]['original'],cfg)
            n,cash=[0,0],[0,0]
            for r,t in zip(b[k],b['U']):
                if r['q']:
                    assert np.array_equal(r,t)
                    flag=int(46-entry['T'][r['day'],r['j']]>6)
                    n[flag]+=1
                    cash[flag]+=int(r['net'])
            assert n==v[k]['length'] and [x/100 for x in cash]==v[k]['length_net']
    p.prove_pairs=prove
    return entry
