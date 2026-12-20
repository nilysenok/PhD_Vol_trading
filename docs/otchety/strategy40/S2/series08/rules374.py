"""One independently observed evening shock, one holder, no peer purchase."""
from dataclasses import replace
from fractions import Fraction
import numpy as np
from k12dev import NAMES
from rules81 import SECTORS
from series07.late import fall
from series07.rules305 import OTHERS
from series07.rules333 import changes
from . import horizon
from .horizon import VARIABLE,trade,CONDITIONAL as PAIRS,coverage
from .priority import FILES as OLD

FILES=(*OLD,'../series07/rules305.py','../rules81.py','../series04/verify_path.py',
       'verify_hours.py','test_hours.py')
GROUPS=[*horizon.GROUPS,('W',)]


def ratio(p,i,j,h=None):
    value=p.close[i,j,50] if h is None else p.close[h,j,1]
    return Fraction(str(value))/Fraction(str(p.open[i,j,49]))


def peer(p,t,j):
    if p.fall[t,j] or not p.present[t,j,49:51].all():
        return -1
    candidates=[v for v in OTHERS.get(j,[]) if p.fall[t,v]]
    if not candidates:
        return -1
    v=min(candidates,key=lambda v:(ratio(p,t,v),v))
    return v if ratio(p,t,v)<ratio(p,t,j) else -1


def choose(p,k,i,j,t,o,q,cost,cfg):
    if k=='W':
        return 440
    if t>=0:
        return 224
    if k=='U':
        return 440
    if k=='B':
        return 224 if np.delete(p.fall[i+3],j).sum()>=2 else 440
    mate=peer(p,i+3,j)
    if mate<0:
        return 224
    if k=='C':
        for h in range(4,8):
            if np.isfinite(p.close[i+h,[j,mate],1]).all() and ratio(p,i+3,mate,i+h)>=ratio(p,i+3,j,i+h):
                return h*54+8
    return 440


choose.conditional=True


def regular(p):
    m=np.zeros_like(p.present[:,:,0])
    for h,s in enumerate(SECTORS):
        m[p.first+3*h:len(m)-8:12,[NAMES.index(n) for n in s.split()]]=True
    return m


def rules(p):
    r=horizon.run(p,choose)
    p.fall=fall(p,49,51)
    m=regular(p)
    blank=np.full_like(r['T'].reference,np.nan)
    p.entries['W']=np.where(m,25,2)
    r['W']=replace(r['T'],signal=m,accept=m&np.isfinite(p.close[:,:,24]),
                   reference=blank,shock=blank,scale=blank)
    return r


def detail(p,b,arr,cfg):
    z=horizon.detail(p,b,arr,cfg)
    for k in 'ABC':
        z[k].update(ordinary=changes(p,b[k],b['W'],cfg))
        if k=='B':
            continue
        net=np.zeros((2,2))
        for x,t in zip(b[k],b['T']):
            if x['sell']==t['sell']:
                continue
            d,j=int(x['day']),x['j']
            i=p.first+d
            mate=peer(p,i+3,j)
            assert mate>=0
            def price(a):
                return p.open[i+a['sell']//54,mate,a['sell']%54]
            move=(price(x)-price(t))/p.open[i,mate,x['buy']]
            if np.isfinite(move):
                net[int(d>=p.split)]+=[1,(x['net']-t['net']-x['debit']*move)/100]
        z[k]['sector']=net
    return z


def power(k,s):
    return coverage(s,'W') and horizon.condition_power(k,s)


def checks(k,s):
    return dict(**horizon.condition_checks(k,s),ordinary=min(s['base']['extra'][k]['ordinary']['scaled'])>0)
