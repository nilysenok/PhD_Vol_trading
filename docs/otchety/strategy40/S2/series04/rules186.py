"""Lagged market sensitivity and simultaneous trading hours."""
from dataclasses import replace
import numpy as np
from .longbook import block,order,GROUPS,PAIRS
from .rules180 import scale,normalized
from .rules181 import lag,extreme
from .rules182 import path

FILES=('rules180.py','rules181.py','rules182.py')
MATCH=False


def slope(y,i):
    change=np.log(y/lag(y))
    market=np.log(i/lag(i))
    def center(a):
        w=np.lib.stride_tricks.sliding_window_view(a,60,axis=0)
        return w-w.mean(2,keepdims=True)
    a,b=center(change),center(market)
    den=(b*b).sum(2)
    result=np.full_like(y,np.nan)
    result[59:]=np.divide((a*b).sum(2),den,out=result[59:],where=den>0)
    return lag(result,5)


def weekly(p):
    y=p.close[:,:,45]
    x=np.log(y/lag(y,5))
    _,b,_,m=path(y)
    i=p.market[:,45,3,None]
    u=np.log(i/lag(i,5))
    return x,u,(x<0)&b&m


def delayed(p,z,s,u):
    signal=lag(block(p,u,5))==1
    return replace(order(p,lag(z),lag(s),signal,224,8),reference=lag(p.close[:,:,45]))


def rules(p):
    x,u,e=weekly(p)
    y=p.close[:,:,45]
    i=p.market[:,45,3,None]
    p.beta=slope(y,i)
    r=np.log(y/p.open[:,:,1])-np.log(i/p.market[:,1,0,None])
    hours=r+sum(lag(r,a) for a in range(1,5))
    books={}
    for k,z in zip('ABCD',(x-p.beta*u,x-u,hours,x-u)):
        _,s,a=extreme(z)
        books[k]=delayed(p,z,s,e&a&((u>0) if k=='B' else True))
    return books


def compare(p,b,arr):
    return {k:dict(comparison=normalized(scale(p,b[k]),scale(p,b['D'])),
                   same=((arr[k]['debit']>0)&(arr['D']['debit']>0)).sum()) for k in 'ABC'}


def detail(p,b,arr,cfg):
    extra=compare(p,b,arr)
    r=b['A'][b['A']['q']>0]
    t,j=r['day']+p.first,r['j']
    beta=p.beta[t-1,j]
    mv=p.market[t+r['sell']//54,r['sell']%54,0]/p.market[t,r['buy'],0]-1
    w=r['net']-r['debit']*beta*mv
    extra['A'].update(beta=[np.nansum(w[v])/100 for v in (r['day']<p.split,r['day']>=p.split)])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,beta=k!='A' or min(t['beta'])>0)
