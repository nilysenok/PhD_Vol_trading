"""One record per name. Priority is decided across available names."""
from dataclasses import replace
import numpy as np
from series03.rules161 import recovery
from .longbook import block,order,PAIRS,GROUPS
from .rules180 import scale,normalized
from .rules181 import week
from .rules183 import FILES as PRIOR

FILES=(*PRIOR,'rules183.py')
MATCH=False


def schedules(p,h,w,r):
    e=block(p,h|w|r,5)
    short=h&e
    long=(w|r)&e
    a=short|(e&~short.any(1,keepdims=True))
    b=long|(e&~long.any(1,keepdims=True))
    return e,short,long,a,b,w&r&e


def rules(p):
    z,s,h=recovery_values(p)
    (_,_,w),(_,_,r),_=week(p)
    e,p.h,p.w,a,b,c=schedules(p,h,w,r)
    d=order(p,z,s,e,np.where(p.h,62,278))
    return dict(D=d,A=replace(d,accept=a),
                B=replace(d,accept=b,anchor=np.where(p.w,278,62)),
                C=replace(d,accept=c,anchor=np.full_like(z,278)))


def recovery_values(p):
    m=recovery(p)
    return m.shock,m.scale,m.signal


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    same=(p.h&p.w)[d['day']+p.first,d['j']]&(d['q']>0)
    for k in 'ABC':
        x=b[k]
        v=(arr[k]['net']-arr['D']['net']).sum(1)
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,d)),
                      overlap=same.sum(),same=(x['net']-d['net'])[same].sum()/100,
                      conflicts=(p.h.any(1)&p.w.any(1)).sum(),
                      omitted=d['net'][x['q']==0].sum()/100,without=(v.sum()-v.max())/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,without=t['without']>0)
