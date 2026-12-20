"""One source per date, equal budget for each of the two names before posting."""
from dataclasses import replace
import numpy as np
from series04.rules211 import GROUPS,PAIRS,common
from .rules252 import strongest,full,lag,FILES as PRIOR
from .rules232 import SETS,SECTOR,FILES as MORE

FILES=(*PRIOR,*MORE,'rules252.py','rules232.py')


def choose(k,j,r,high,low,gain):
    if k=='A':
        ok=(SECTOR==SECTOR[j])&(SECTOR[j]>=0)&high&(r>=1)&np.isfinite(gain)
        score=-gain
    elif k=='B':
        ok=low&(r<1)
        score=abs(r-r[j])
    else:
        ok=high&(r>1)
        score=abs(np.log(r)+np.log(r[j]))
    ok[j]=False
    return int(np.where(ok,score,np.inf).argmin()) if ok.any() else None


def rules(p):
    n=full(p)
    y=p.close[:,:,45]
    high=lag(strongest(y))==1
    low=np.zeros_like(high)
    history=np.lib.stride_tricks.sliding_window_view(y[:-2],50,axis=0)
    low[51:]=history[:,:,-1]<=history.mean(2)
    gain=lag(y,2)/lag(y,22)
    r=p.close[:,:,1]/p.close[:,:,0]
    out={}
    p.peer={}
    for k,h in GROUPS:
        left,right=np.zeros_like(high),np.zeros_like(high)
        busy=np.full(r.shape[1],-1)
        for i in np.flatnonzero(n.signal.any(1)):
            j=np.where(n.signal[i],r[i],np.inf).argmin()
            v=choose(k,j,r[i],high[i],low[i],gain[i])
            if v is None or max(busy[j],busy[v])>=i:
                continue
            busy[j]=busy[v]=i+4
            left[i,j]=right[i,v]=True
            p.peer[k,i,j]=v
            p.peer[h,i,v]=j
        out[k]=replace(n,signal=left,accept=left)
        out[h]=replace(n,signal=right,accept=right)
    return out


def detail(p,b,arr,cfg):
    extra={}
    for k,h in GROUPS:
        x,y=b[k],b[h]
        assert np.array_equal(x['day'],y['day']) and np.array_equal(x['limit'],y['limit'])
        assert (x['j']!=y['j']).all()
        extra[k]=dict(**common(p,x,y),unpaired=((x['q']==0)!=(y['q']==0)).sum())
    return extra


def checks(k,s):
    return dict(trim=min(s['base']['extra'][k]['delta_cut'])>0)
