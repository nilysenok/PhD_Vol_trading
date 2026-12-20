"""Reconcile occupied hours across two stand-alone books without spending cash twice."""
import numpy as np
from .priority import (FILES as OLD,VARIABLE,MATCH,trade,checks as required,changes,
                       coverage,make,detail as summary)

FILES=(*OLD,'combined.py')


def overlap(p,evening,day):
    stamps={}
    for v in day[day['q']>0]:
        base=54*int(v['day'])
        stamps.setdefault(v['j'],[]).append((base+int(v['buy']),base+int(v['sell'])))
    active=p.present[p.first:].transpose(1,0,2).reshape(17,-1)
    result=np.zeros((2,3,3),np.int64)
    for a in evening[(evening['origin']==2)&(evening['q']>0)]:
        d,j=int(a['day']),a['j']
        start=d*54+int(a['buy'])
        end=d*54+int(a['sell'])
        both=[(l,r) for l,r in stamps.get(j,[]) if start<r and end>l]
        bars=sum(int(active[j,max(start,l):min(end,r)].sum()) for l,r in both)
        key=0 if not both else 1 if both[0][0]<start else 2
        result[int(d>=p.split),key]+=[1,int(a['net']),bars]
    return result/[1,100,1]


def extra(p,b,arr,cfg,pairs,second):
    z=summary(p,b,arr,cfg,pairs)
    for k in b:
        z[k].update(overlap=overlap(p,b[k],b['X']))
        if k in 'ABC':
            z[k].update(other=changes(p,b[k],b[second],cfg),
                        alternative=[v.sum()/100 for v in np.split(arr[k]['net']-arr[second]['net'],[p.split])])
    return z


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(**required(k,s),other=min(*t['alternative'],*t['other']['scaled'])>0)
