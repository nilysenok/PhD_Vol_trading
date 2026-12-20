"""Last 20 consecutive sessions. No current trading volume used for selection."""
import numpy as np
from .corridor import departure
from .select import GROUPS,PAIRS,VARIABLE,MATCH,FILES as BASE,rules_for,power,checks as required
from .rules384 import detail as describe

FILES=(*BASE,'rules384.py','verify_capacity.py','test_capacity.py')


def forms(x,low,close):
    if len(x)!=20 or not np.isfinite(x).all():
        return (False,)*3
    weekly=np.median(x.reshape(4,5),axis=1)
    return (weekly.max()<=2*weekly.min(),x[-2]<np.median(x[:-2])<x[-1],
            x[-1]<np.median(x[:-1]) and 10000000*low>=1005*10028*close)


def rules(p):
    def selector(n):
        def match(p,h,v):
            use=departure(p,h,v)
            for i,j in zip(*np.where(use)):
                z=slice(i-20,i)
                x=np.where(p.present[z,j,53],p.volume[z,j,h]*p.low[z,j,h],np.nan)
                use[i,j]=forms(x,v[0][i,j],v[4][i,j])[n]
            return use
        return match
    return rules_for(p,dict(A=selector(0),B=selector(1),C=selector(2),T=departure))


def detail(p,b,arr,cfg):
    extra=describe(p,b,arr,cfg)
    def both(z):
        return np.array([s.sum() for s in np.split(z,[p.split])])
    for k in 'ABC':
        x,y=[both(arr[t]['exp']) for t in (k,'T')]
        up,down=[both(arr[t]['net']) for t in (k,'T')]
        extra[k]['loaded']=np.minimum(x,y)*(up/np.maximum(x,1e-14)-down/np.maximum(y,1e-14))/100
    return extra


def checks(k,s):
    return dict(required(k,s),time=min(s['base']['extra'][k]['loaded'])>0)
