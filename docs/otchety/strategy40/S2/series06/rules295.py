"""Only after a completed afternoon can a short relative reversal be added."""
import numpy as np
from series04.rules178 import recovery,FILES as PRIOR
from series04.longbook import block
from .rules267 import shocks,detail as ordinary
from .rules292 import sources,build,contrast,coverage,MATCH,VARIABLE,GROUPS,FILES as OLD
FILES=(*OLD,*PRIOR,'rules292.py','../series04/rules178.py')
PAIRS=[('A','D',0.),('B','T',0.),('C','T',0.)]


def combine(p,d,t):
    hold=np.full(d.shape[1],-1)
    selected=np.zeros_like(d,int)
    for i in range(p.first,len(d)):
        free=hold<i
        first=free&t[i]
        night=free&~first&d[i]
        selected[i,first]=2
        selected[i,night]=3
        hold[first]=i+4
        hold[night]=i+1
    return selected


def rules(p):
    src=sources(p)
    h=recovery(p)
    src[3]=h,46
    d=block(p,h.signal,1)
    t=src[2][0].signal
    a=d&shocks(p)[2].any(2)
    b=t&~np.roll(d,1,0)
    code=dict(A=3*a,B=2*b,C=combine(p,d,t),D=3*d,T=2*t)
    due={k:np.where(v==3,62,224) for k,v in code.items()}
    return build(p,src,code,due)


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        ref='T' if k in 'BCT' else 'D'
        proxy={k:x,'D':b[ref]}
        rows={k:arr[k],'D':arr[ref]}
        extra[k]=ordinary(p,proxy,rows,cfg)[k]
        used=x['q']>0
        night=x['origin']==3
        extra[k].update(counts=[(used&(x['origin']==h)).sum() for h in range(1,5)],
                        pieces=[x['net'][x['origin']==h].sum()/100 for h in range(1,5)],
                        by_night=[x['net'][night&m].sum()/100 for m in (x['day']<p.split,x['day']>=p.split)])
        if k in 'ABC':
            extra[k].update(left=contrast(p,x,b['D']),right=contrast(p,x,b['T']))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(both_anchors=all(min(t[label]['scaled'])>0 for label in ('left','right')),
                night=k!='C' or min(t['by_night'])>0)


def power(k,s):
    return coverage(s,'DT')
