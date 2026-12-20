"""Calendar distance at order time, no access to the next date."""
from dataclasses import replace
import numpy as np
from .daily import sources
from .auction import opening
FILES=('auction.py',)
GROUPS=[tuple('ABCDT')]
PAIRS=[('A','D',0.),('B','T',0.),('C','T',0.)]


def distance(calendar):
    return np.r_[0,np.diff(calendar.values.astype('datetime64[D]')).astype(int)]


def rules(p):
    z=sources(p)
    u=opening(p)
    e=u.signal&z['base']
    d=z['own']&z['base']
    holiday=(distance(p.calendar)>=3)[:,None]
    thin=np.isfinite(u.anchor).sum(1,keepdims=True)<17
    t=replace(u,signal=e,accept=e)
    a=replace(u,signal=d,accept=d,shock=z['x'],scale=z['s'],anchor=z['ref'])
    return dict(A=replace(a,accept=d&holiday),B=replace(t,accept=e&holiday&(abs(z['x'])<=z['s'])),
                C=replace(t,accept=e&holiday&thin),D=a,T=t)


def detail2(p,b,arr,cfg):
    info={}
    long=distance(p.calendar)[p.first:]>3
    for k in 'ABC':
        daily=arr[k]['net'].sum(1)
        dates=arr[k]['active'].any(1)
        info[k]=dict(dates=sum(dates&long),net=daily[long].sum()/100,
                     without=(daily.sum()-daily.max())/100)
    return info
