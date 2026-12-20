"""Priced share quantity before the arrival of the first bar."""
from dataclasses import replace
import numpy as np
from .night import info,normal
from .rules161 import recovery,GROUPS,PAIRS,FILES as HISTORY
FILES=(*HISTORY,'rules161.py')


def rules(p):
    d=recovery(p)
    p.hold=d.signal
    return {k:replace(d,exit=t) for k,t in zip('ABCD',['shares','shares_cap','shares_once','hold'])}


def detail2(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        w=np.minimum(x['debit'],y['debit'])
        v=w*(x['net']/x['debit'].clip(min=1)-y['net']/y['debit'].clip(min=1))
        m=[x['day']<p.split,x['day']>=p.split]
        delta=x['q']!=b['A']['q']
        extra[k]=dict(**info(p,x),equal=[v[g].sum()/100 for g in m],pairs=[(w[g]>0).sum() for g in m],
                      changes=[delta[g].sum() for g in m],old=y['net'][x['q']==0].sum()/100,
                      debit=(x['debit']-y['debit']).sum()/100)
    return extra


def checks(k,s):
    t=normal(k,s)
    if k=='B':
        a=s['base']['arms']
        t['pressure']=a[k]['over_sell']<a['A']['over_sell']
    return t


def power(k,s):
    v=s['extra'][k]
    return min(v['pairs'])>=20 and (k!='B' or min(v['changes'])>=10)
