"""Non-overlapping slices of a daily opportunity."""
from dataclasses import replace
import numpy as np
from book import price,charge
from audit import integer,amount
from .rules98 import rules as prior

FILES=('rules98.py',)
GROUPS=[tuple('ABCD')]
PAIRS=[(k,'D',0.) for k in 'ABC']


def rules(p):
    r=prior(p)['C']
    return {k:replace(r,entry=t,end=u) for k,(t,u) in zip('ABCD',[(1,10),(10,31),(31,51),(1,51)])}


def cash(q,row,cfg):
    x,f=charge(q,price(row['o'],cfg.bp))
    y,g=charge(q,price(row['x'],-cfg.bp))
    a,b=amount(row['o'],q,cfg.bp),amount(row['x'],q,-cfg.bp)
    assert (x,y,f,g)==(integer(a),integer(b),integer(a/2000),integer(b/2000))
    return y-x-f-g,f+g


def detail2(p,b,arr,cfg):
    a,m,z,d=[b[k] for k in 'ABCD']
    ok=np.minimum.reduce([v['q'] for v in b.values()])>0
    ok&=(a['sell']==m['buy'])&(m['sell']==z['buy'])&(z['sell']==d['sell'])
    total=np.zeros((4,2),np.int64)
    for i in np.flatnonzero(ok):
        rows=[v[i] for v in (a,m,z,d)]
        q=int(min(r['q'] for r in rows))
        assert rows[0]['o']==rows[-1]['o'] and rows[2]['x']==rows[-1]['x']
        assert rows[0]['x']==rows[1]['o'] and rows[1]['x']==rows[2]['o']
        total+=np.array([cash(q,r,cfg) for r in rows])
    return dict(n=ok.sum(),net=total[:,0]/100,fee=total[:,1]/100)
