"""K712. Transfer three predeclared clock contrasts to the K642 estimator."""
import numpy as np
from . import queue708 as pairs, queue639 as solver
from .cache621 import PARENTS

CHANNELS={s:s+'R' for s in 'SVA'}
MODELS=[s+k for s in CHANNELS for k in solver.MODES]
ALIAS=dict(zip(solver.MODELS,MODELS))
PAIRS=[(s+'R',r) for s in CHANNELS for r in ['XP']+[s+k for k in 'LEGUC']]


def controls(s):
    return [*PARENTS]+[s+k for k in 'LEGUC']


def split(y,pred):
    aliases={k:pred[r] for k,r in ALIAS.items() if k.endswith('R')}
    for row in solver.split(y,dict(XP=pred['XP'],**aliases)):
        row['signal']=ALIAS[row['signal']]
        yield row


def columns(d,x,days):
    c,y=pairs.features(d,x,days)
    return np.column_stack((c[:,[0,1,8,5,7]],y[:,[0,3,6,1,4,7,2,5,0]]))


def features(panel,axis,slots,names,days):
    out=[]
    for i,name in enumerate(names):
        d=panel.loc[panel.ticker==name,'date'].to_numpy('datetime64[D]')
        out.append(columns(d,slots[axis.searchsorted(d),i],days))
    return np.stack(out,axis=1)


def prepare(key,names,days,v,y,x,xp,ask,out):
    if not np.array_equal(~np.isnat(v),np.isfinite(y)):
        raise ValueError('calendar')
    ready=(x[:,:,2]>0)&(y>=0)
    t,i=np.where(ready)
    w=1./ready.sum(1)[t]
    n=int(ready.any(1).sum())
    nv=len(np.unique(v[ready]))
    for j,name in enumerate(names):
        use=i==j
        count=int(use.sum())
        avail=int((ask[:,j,2]>0).sum())
        out['support'].append(dict(**key,ticker=name,pairs=count,dates=len(np.unique(v[ready][use])),
                                   weight=w[use].sum(),origins=n,pooled=nv,usable=avail,
                                   active=int(min(n,nv)>=22 and min(count,avail)>0)))
    return [(days[t],v[ready],w,i,x[ready],y[ready]/xp[ready])]


def issue(key,names,archive,cut,x,base,out):
    forecast,params,_,means=solver.apply(archive,cut,x,base,[x[:1],x[:-1]])
    for row in params:
        row['rule']=ALIAS[row['rule']]
        out['params'].append(dict(**key,**row))
    for row in means:
        row['ticker']=names[row['ticker']]
        out['centers'].append(dict(**key,**row))
    prices={name:forecast[k] for k,name in ALIAS.items()}
    np.testing.assert_array_equal(prices['SC'],prices['AE'])
    return prices
