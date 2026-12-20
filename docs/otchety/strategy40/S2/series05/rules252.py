"""One source tested against two regular calendars and a delayed same-name purchase."""
import numpy as np
from dataclasses import replace
from .rules245 import full,FILES as PRIOR
from .rules230 import strongest,lag
from .rules224 import MATCH,scale,normalized,FILES as MORE
from series04.rules211 import common
from series04.longbook import block

FILES=(*PRIOR,*MORE,'rules245.py','rules224.py','rules230.py','../series04/rules211.py',
       '../series04/rules184.py','../series04/rules182.py')
GROUPS=[tuple('ABCDTU')]
PAIRS=[(k,d,0.) for k,d in zip('ABC','DTU')]


def shifts(p,e):
    raw,late=np.zeros_like(e),np.zeros_like(e)
    p.move={}
    for j in range(e.shape[1]):
        dates=np.flatnonzero(e[:,j])
        free=p.first
        for i in dates:
            prior=dates[dates+4<i][-5:]
            if len(prior)<5:
                continue
            spans=[next((h+1 for h in range(4) if p.close[t+h,j,45]>=p.close[t,j,0]),5) for t in prior]
            t=i+int(np.median(spans))
            if t<free or t+4>=len(e):
                continue
            raw[i,j]=late[t,j]=True
            p.move[i,j]=t,j
            free=t+5
    return raw,late


def rules(p):
    n=full(p)
    hot=strongest(p.close[:,:,45])
    new=hot&~(lag(hot)==1)
    days=p.calendar
    a=np.zeros_like(hot)
    for t in np.flatnonzero(days.weekday==2):
        i=days.searchsorted(days[t]-np.timedelta64(2,'D'))
        a[t]=new[i:t+1].any(0)
    d,j=np.indices(hot.shape)
    b=hot&((d+j-p.first)%6==0)&(p.close[:,:,1]>=p.close[:,:,0])
    c,u=shifts(p,n.signal)
    out=dict(A=n,B=n)
    for k,m in zip('DTCU',(block(p,a,4),b,c,u)):
        e=m&(d>=p.first)&(d+4<len(d))
        out[k]=replace(n,signal=e,accept=e)
    return out


def detail(p,b,arr,cfg):
    extra={}
    assert np.array_equal(b['A'],b['B'])
    for k,d,_ in PAIRS:
        x,y=b[k],b[d]
        same=(arr[k]['q']>0)&(arr[d]['q']>0)
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,y)),same=same.sum())
    lookup={(r['day']+p.first,r['j']):r for r in b['U']}
    x=b['C']
    y=np.array([lookup[p.move[r['day']+p.first,r['j']]] for r in x],dtype=x.dtype)
    t=common(p,x,y)
    extra['C'].update(matches=t['paired'],delayed=t['equal'],distance=np.bincount(y['day']-x['day'],minlength=6))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(relative=min(t['delayed' if k=='C' else 'comparison'])>0,trim=min(t['delta_cut'])>0)


def power(k,s):
    return k!='C' or min(s['extra'][k]['matches'])>=20
