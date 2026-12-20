"""Only a strict price pass enables modeled passive fills. No known queue."""
import numpy as np


def route(p,i,j,k,rule,forecast,passive=True):
    mode=rule.exit
    if mode.startswith('null_'):
        mode=mode[5:]
        passive=False
    limit=rule.anchor[i,j]
    if not p.present[i,j,k]:
        return k,np.nan,False,'no_open'
    if passive and p.low[i,j,k]<limit:
        return k,limit,True,'limit1'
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
    if mode=='retry':
        return k+2,p.open[i,j,k+2],False,'rescue' if p.present[i,j,k+2] else 'no_open'
    return k+1,np.nan,False,'expired'
