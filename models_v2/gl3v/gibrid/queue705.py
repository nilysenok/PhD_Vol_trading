"""K708. Learn conditional means of an exact partition of the ratio."""
import numpy as np
from .queue703 import CODES
from .cache621 import PARENTS
from .queue639 import split as reciprocal, CHANNELS as AXES

MODELS='000 C00 0P0 00M CP0 C0M 0PM CPM B00 CB0 CBM CMM CPP CMP CPL CPD CCC PPP MMM BBB ZZZ JJJ'.split()
CHANNELS={'S':'C00','V':'CP0','A':'CPM'}
PAIRS=[(r,'XP') for r in CHANNELS.values()]+[('C00','000'),('CP0','C00'),('CPM','CP0')]


def controls(s):
    if s=='A':
        return list(PARENTS)+[k for k in MODELS if k!='CPM']
    return list(PARENTS)+'000 CCC PPP MMM BBB ZZZ JJJ'.split()+(
        ['B00'] if s=='S' else ['C00','0P0','CB0','CMM'])


def split(y,pred):
    keys={k+'R':r for k,r in zip(AXES,CHANNELS.values())}
    aliases={k:pred[r] for k,r in keys.items()}
    for row in reciprocal(y,dict(XP=pred['XP'],**aliases)):
        row['signal']=keys[row['signal']]
        yield row


def close(x,y):
    if not np.all(np.abs(x-y)<=1.e-11*(1.+np.abs(y))):
        raise AssertionError('not coherent')


def pieces(y,q,xp):
    r=y/xp
    u=y/(y+4.*q)
    a=np.stack(((1.-u)**2,2.*u*(1.-u),u*u),axis=-1)*r[...,None]
    close(a.sum(-1),r)
    if not np.isfinite(a).all() or (a<0.).any():
        raise ValueError('bad mass')
    return a


def states(c):
    return {'0':np.zeros(c.shape[:-1],dtype=int),
            **{k:c[...,j] for j,k in enumerate(CODES) if j},
            'J':4*c[...,2]+2*c[...,3]+c[...,4]}


def cells(dates,x,r,c,parent,parent_r):
    for k,index in states(c).items():
        size={'0':1,'J':8}.get(k,2)
        pseudo=22./size
        total=np.zeros(3)
        for j in range(size):
            mask=index==j
            n=mask.sum()
            a=(x[mask].sum(0)+pseudo*parent)/(n+pseudo)
            close(a.sum(),(r[mask].sum()+pseudo*parent_r)/(n+pseudo))
            total+=a*(n+pseudo)
            yield k,j,n,len(np.unique(dates[mask])),a
        close(total,x.sum(0)+22.*parent)


def train(v,y,q,c,xp,ask,key,names,out,outer):
    t,i=np.nonzero(~np.isnat(v)&(c[:,:,0]==1))
    w=v[t,i]
    x=pieces(y[t,i],q[t,i],xp[t,i])
    r=y[t,i]/xp[t,i]
    fit={}
    for j,name in enumerate(names):
        own=i==j
        other=~own
        donor=w[other]
        dates=len(np.unique(donor))
        pos=min(len(np.unique(donor[column>0.])) for column in x[other].T)
        ready=dates>=22 and pos>=2 and own.any()
        valid=ask[:,j,0].astype(bool)
        nstates=len(np.unique(ask[valid,j,1:],axis=0))
        out['support'].append(dict(**key,ticker=name,n=own.sum(),dates=len(np.unique(w[own])),
            parent_n=len(donor),parent_dates=dates,positive=pos,ready=int(ready),
            requests=len(ask),usable=valid.sum(),states=nstates,active=int(ready and valid.any())))
        if outer:
            if len(np.unique(w[own]))!=own.sum():
                raise ValueError('dates')
            for k,col in enumerate(x[own].T):
                s=col.sum()
                out['mass'].append(dict(**key,ticker=name,j=k,
                    peak=col.max()/s if s else np.nan,effective=s*s/np.sum(col**2) if s else np.nan))
        if not ready:
            continue
        model={}
        for k,a,n,nv,mu in cells(w[own],x[own],r[own],c[t[own],j],
                                 x[other].mean(0),r[other].mean()):
            if k not in model:
                model[k]=[]
            model[k].append(mu)
            out['cells'].append(dict(**key,ticker=name,flag=k,state=a,n=n,dates=nv,
                                      m0=mu[0],m1=mu[1],m2=mu[2]))
        fit[j]={k:np.stack(z) for k,z in model.items()}
    return fit


def predict(fit,c,xp):
    prices={r:xp.copy() for r in MODELS}
    for j,m in fit.items():
        valid=c[:,j,0].astype(bool)
        values={k:m[k][ix] for k,ix in states(c[valid,j]).items()}
        for rule,a in prices.items():
            mult=sum(values[k][:,pos] for pos,k in enumerate(rule))
            if not (np.isfinite(mult)&(mult>0)).all():
                raise ValueError('price')
            a[valid,j]*=mult
    return prices
