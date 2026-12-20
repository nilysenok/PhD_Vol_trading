"""Reopen the extension decision only on a second price shock after the purchase."""
import numpy as np
from series08 import horizon
from series08.horizon import VARIABLE,GROUPS,PAIRS,trade,pairs
from .corridor import departure,window,TIMES

FILES=(*horizon.FILES,'../series08/horizon.py','verify_free.py','test_free.py')


def setback(p,i,j,b):
    for day in range(4):
        for h,x in p.moves.items():
            if day*54+h-3>b and x[i+day,j]:
                return day*54+h
    return -1


def deadline(p,k,i,j,b,n):
    if n>=0:
        return 224
    first=setback(p,i,j,b)
    if first<0:
        return 440
    if k=='A':
        return 224
    d,h=divmod(first,54)
    mid=np.median(p.close[i+d,j,h-9:h-3])
    if k=='B':
        return 440 if (p.close[i:i+4,j].ravel()[first:]>=mid).any() else 224
    target=max(mid,p.origin_price[i,j])
    for day in range(d,7):
        if (p.close[i+day,j,h if day==d else 0:]>=target).any():
            return max(4,day+1)*54+8
    return 440


def rules(p):
    p.moves={h:departure(p,h,window(p,h)) for h in TIMES}
    def decide(p,k,i,j,n,o,q,cost,cfg):
        return deadline(p,k,i,j,int(p.entries[k][i,j])+cfg.delay,n)
    out=horizon.run(p,decide)
    p.origin_price=out['T'].reference
    p.extra_fields.append(('fresh','i2'))
    def before(p,k,a,cfg,earlier):
        a['fresh']=-1
    def after(p,k,a,r,cfg,money,w):
        if a['q'] and k!='X':
            a['fresh']=setback(p,p.first+int(a['day']),a['j'],int(a['buy']))
        return r.entry
    p.prepare,p.secondary=before,after
    return out


def detail(p,b,arr,cfg):
    extra=horizon.detail(p,b,arr,cfg)
    ref=b['U'].copy()
    mask=ref['nday']>=0
    ref[mask]=b['T'][mask]
    for k in 'ABC':
        x=b[k]
        other=(x['nday']<0)&(x['fresh']<0)&(x['q']>0)
        extra[k].update(previous=pairs(p,x,ref),new=((x['fresh']>=0)&(x['nday']<0)).sum(),
                        repeat=[other.sum(),(x['net']-b['T']['net'])[other].sum()/100])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(**horizon.core(k,s),old=min(*t['previous']['profit'],*t['long']['profit'])>0)


def power(k,s):
    return horizon.power(k,s) and min(s['extra'][k]['previous']['changes'])>=10
