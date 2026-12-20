"""Only a strict price pass enables modeled passive fills. No known queue."""
import numpy as np


def route(p,i,j,k,rule,forecast,passive=True):
    mode=rule.exit
    if mode.startswith('null_'):
        mode=mode[5:]
        passive=False
    if mode=='phase' and k>=4:
        return k,np.nan,False,'phase'
    limit=rule.anchor[i,j]
    if not p.present[i,j,k]:
        return k,np.nan,False,'no_open'
    if passive and p.low[i,j,k]<limit:
        return k,limit,True,'limit1'
    if (mode=='phase' or
        (mode=='depleted' and p.close[i,j,k]*1.0022>=np.sqrt(p.open[i,j,1]*p.close[i,j,2])) or
        (mode=='follows' and not p.market[i,k,3]>=p.market[i,2,3])):
        return k,np.nan,False,mode
    if mode=='night_cancel' and not p.market[i,k,3]>=p.market[i,45,3]:
        return k,np.nan,False,'cancel'
    if mode=='kept' and p.close[i,j,k]>=np.sqrt(limit*p.close[i-2,j,51]):
        return k,np.nan,False,'recovered'
    if mode=='refill':
        eligible=np.flatnonzero(p.low[i,j,k:6]*p.volume[i,j,k:6]>=forecast/2)
        if not len(eligible):
            return k,np.nan,False,'thin'
        k+=eligible[0]
    if mode=='once':
        return k,np.nan,False,'expired'
    if mode=='withdraw' and p.low[i,j,k]*p.volume[i,j,k]<forecast/2:
        return k,np.nan,False,'withdrawn'
    if not p.present[i,j,k+1]:
        return k+1,np.nan,False,'no_open'
    if mode=='retry':
        limit=.999*p.close[i,j,k]
    if passive and p.low[i,j,k+1]<limit:
        return k+1,limit,True,'limit2'
    if mode in ('retry','night_buy'):
        return k+2,p.open[i,j,k+2],False,'rescue' if p.present[i,j,k+2] else 'no_open'
    return k+1,np.nan,False,'expired'
