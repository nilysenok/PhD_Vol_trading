"""Loss of an earlier price area in consecutive bars and a failed recovery."""
import numpy as np
from .milestone import GROUPS,PAIRS,VARIABLE,FILES,setup,detail as summary,checks,power


def detect(p,k,i,j,b,o,q,cfg,r):
    if k in 'TF':
        return -1
    if k=='C':
        x=p.close[i,j,b:51]
        ok=np.logical_or.accumulate(x>=r['floor'])&(x<r['floor'])
    else:
        size=2 if k=='A' else 6
        threshold=p.band[k][3][i,j] if k=='A' else r['floor']
        y=p.high[i,j,b:51]
        ok=np.lib.stride_tricks.sliding_window_view(y,size).max(1)<threshold
        b+=size-1
    return b+int(ok.argmax()) if ok.any() else -1


def target(p,k,i,j,b,t,cfg):
    if k=='F':
        return b+6-cfg.delay
    return t+1 if t>=0 else 51


def rules(p):
    return setup(p,detect,fallback=target)


def benefit(p,x,y):
    diff=x['net']-y['net']
    mask=x['sell']!=y['sell']
    parts=[mask&(x['day']<p.split),mask&(x['day']>=p.split)]
    gain=diff>0
    better=gain&(y['net']<0)
    recovered=(x['trigger']>=0)&(x['hit']>x['trigger'])
    return [[(m.sum(),y['net'][m].sum()/100,diff[m].sum()/100) for m in
             (part&better,part&gain&~better,part&~gain,part&recovered)] for part in parts]


def detail(p,b,arr,cfg):
    extra=summary(p,b,arr,cfg)
    for k in 'ABC':
        extra[k]['benefit']=benefit(p,b[k],b['T'])
    return extra
