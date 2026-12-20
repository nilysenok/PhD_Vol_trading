"""Early exit only on the part left open after another morning decline."""
from dataclasses import replace
import numpy as np
from .longbook import GROUPS,PAIRS
from .rules179 import rules as extended,FILES as PRIOR

FILES=(*PRIOR,'rules179.py')


def deadlines(p,d):
    y=p.close[:,:,45]
    v=np.log(y/p.market[:,45,3,None])
    mid=np.full_like(v,np.nan)
    mid[20:]=np.lib.stride_tricks.sliding_window_view(v[:-1],20,axis=0).mean(2)
    result={k:d.anchor.copy() for k in 'ABC'}
    for t,j in zip(*np.where(d.signal&(d.anchor==278))):
        for i in range(t+1,t+5):
            if v[t,j]<mid[t,j]:
                if result['A'][t,j]==278 and v[i,j]>=mid[t,j]:
                    result['A'][t,j]=54*(i-t)+46
                if result['B'][t,j]==278 and v[i,j]>=mid[i,j]:
                    result['B'][t,j]=54*(i-t)+46
            if result['C'][t,j]==278 and y[i,j]>=y[t-1,j]:
                result['C'][t,j]=54*(i-t)+46
    return result


def rules(p):
    d=extended(p)['B']
    return dict(D=d,**{k:replace(d,anchor=a) for k,a in deadlines(p,d).items()})


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    change=b['A']['sell']!=b['B']['sell']
    masks=[d['day']<p.split,d['day']>=p.split]
    for k in 'ABC':
        x=b[k]
        for field in ('day','j','q','debit','o','buy'):
            assert np.array_equal(x[field],d[field])
        assert np.array_equal(x['net']-x['next_net'],d['net']-d['next_net'])
        early=x['sell']<d['sell']
        assert np.all((d['sell']>=278)|~early)
        delta=x['future_net'][early]-d['future_net'][early]
        extra[k]=dict(early=[(early&m).sum() for m in masks],loss=(early&(x['x']<x['o'])).sum(),
                      diff=[(change&m).sum() for m in masks],last=delta[:,4].sum()/100,
                      before=delta[:,:4].sum()/100)
    return extra
