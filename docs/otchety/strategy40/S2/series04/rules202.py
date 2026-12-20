"""Release dates for the original event, based on previously elapsed sessions."""
from dataclasses import replace
import numpy as np
from .longbook import GROUPS,PAIRS,order,block
from .rules179 import signal,deadlines as morning
from .rules193 import deadlines,FILES as PRIOR
from .rules180 import scale,normalized

FILES=(*PRIOR,'rules193.py','rules180.py')
MATCH=False


def select(p,e,due):
    y=p.close[:,:,45]
    reset=np.zeros_like(e)
    h=np.lib.stride_tricks.sliding_window_view(y[:-1],50,axis=0)
    reset[50:]=h[:,:,-1]<=h.mean(2)
    result={'D':block(p,e,5)}
    for k in 'ABC':
        rows=np.zeros_like(e)
        for j in range(e.shape[1]):
            previous=None
            for t in np.flatnonzero(e[:-5,j]):
                if t<p.first:
                    continue
                if previous is not None:
                    close=previous+int(due[previous,j]//54)
                    if close>=t:
                        continue
                    if k=='A' and not (y[close:t,j]>=y[previous-1,j]).any():
                        continue
                    if k=='C' and not reset[close+1:t,j].any():
                        continue
                rows[t,j]=True
                previous=t
        result[k]=rows
    return result


def rules(p):
    z,s,u=signal(p)
    u[-5:]=False
    d=order(p,z,s,u,morning(p,u)['B'])
    due=deadlines(p,d)['A']
    return {k:replace(d,signal=e,accept=e,anchor=due) for k,e in select(p,u,due).items()}


def detail(p,b,arr,cfg):
    extra={}
    for k in 'ABC':
        x,y=b[k],b['D']
        a=arr[k]['q']>0
        c=arr['D']['q']>0
        def total(r,m):
            return r['net'][m[r['day'],r['j']]].sum()/100
        delta=(arr[k]['net']-arr['D']['net']).sum(1)
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,y)),
                      changed=[v.sum() for v in np.split(a^c,[p.split])],shared=(a&c).sum(),
                      same=total(x,a&c)-total(y,a&c),add=total(x,~c),skip=total(y,~a),
                      without=(delta.sum()-delta.max())/100)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,without=t['without']>0)


def power(k,s):
    return min(s['extra'][k]['changed'])>=10
