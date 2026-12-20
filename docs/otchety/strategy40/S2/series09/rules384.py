"""Re-anchor the windows to different hours before opening the book."""
from book import charge,price
import numpy as np
from .select import GROUPS,PAIRS,VARIABLE,MATCH,FILES,checks,coverage,early,detail as describe
from .corridor import TIMES,window,departure,install,preparation,regular


GRID=dict(A=range(10,41,6),B=range(16,44,3),C=range(15,46,6),T=TIMES)
SLOTS=sorted(set(TIMES)|set(GRID['C']))


def clocks(p):
    hours={k:np.zeros(p.present.shape[:2],int) for k in GRID}
    for t in SLOTS:
        eligible=departure(p,t,window(p,t))
        for k,r in hours.items():
            if t in GRID[k]:
                r[(r==0)&eligible]=t
    hours['W']=regular(p)
    return hours


def rules(p):
    h=clocks(p)
    result=install(p,h,early,SLOTS)
    p.extra_fields.append(('initial','i2'))
    def prepare(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        i,j=p.first+a['day'],a['j']
        f=h['T'][i,j]
        a['initial']=f if k!='W' and f<=h[k][i,j] else 0
    p.prepare=prepare
    return result


def timing(p,x,y,cfg):
    earlier={(r['day'],r['j']):r for r in y if r['q']}
    sums=np.zeros((2,3),np.int64)
    for r in x[x['q']>0]:
        s=earlier.get((r['day'],r['j']))
        if s is None or s['buy']==r['buy']:
            continue
        q=int(min(r['q'],s['q']))
        def pair(t):
            out,fee=charge(q,price(t['x'],-cfg.bp))
            return sum(charge(q,price(t['o'],cfg.bp))),out-fee
        a,b=pair(r)
        c,d=pair(s)
        sums[int(r['day']>=p.split)]+=[c-a,b-d,r['net']-s['net']-(c-a+b-d)]
    return sums/100


def detail(p,b,arr,cfg):
    out=describe(p,b,arr,cfg)
    for k in 'ABC':
        out[k]['timing']=timing(p,b[k],b['T'],cfg)
    return out


def power(k,s):
    t=s['extra'][k]['composition']
    return coverage(s,'TW') and min(t[:,[1,2],0].sum(1))>=20 and min(t[:,[0,1,3],0].sum(1))>=10
