"""K713. Same-time shocks relative to each pair's joint observation history."""
from hashlib import sha256
import numpy as np
from .queue709 import PARENTS,CHANNELS,MODELS,PAIRS,controls,split,prepare,solver,ALIAS

I,J=np.where(~np.eye(17,dtype=bool))


def surprise(b,m):
    x=b*b
    return np.divide(x-m,x+m,out=np.zeros_like(x),where=(x+m)>0.)


def frame(raw):
    if raw.shape!=(23,17,51) or np.isinf(raw).any():
        raise ValueError('calendar')
    hist=raw[:-1]
    obs=np.isfinite(hist)
    ok=np.isfinite(raw[-1])
    val=np.where(obs,hist,0.)
    # Only sums of jointly present observations. No inferred zero change.
    n=np.zeros((17,17,51))
    tot=np.zeros_like(n)
    for seen,b in zip(obs,val):
        n+=seen[:,None,:]&seen[None,:,:]
        tot+=(b*b)[:,None,:]*seen[None,:,:]
    left=np.where(ok,raw[-1],0.)[I]
    right=np.where(ok,raw[-1],0.)[J]
    count=n[I,J]
    use=ok[I]&ok[J]&(count>=2)
    size=use.sum(1)
    yes=size>=3
    denom=np.maximum(count,1)
    a=surprise(left,tot[I,J]/denom)
    bmean=tot[J,I]/denom
    # Previous observed position, with wrap at the first one.
    ids=np.maximum.accumulate(np.where(use,np.arange(51),-1),axis=1)
    back=np.roll(ids,1,axis=1)
    moved=np.take_along_axis(right,np.where(back<0,ids[:,[-1]],back),axis=1)
    def avg(v):
        return np.where(use,v,0.).sum(1)/np.maximum(size,1)
    def measures(y):
        b=surprise(y,bmean)
        z=avg(a)*avg(b)
        common=np.maximum(a,0.)*np.maximum(b,0.)
        x=np.maximum(-a,0.)*np.maximum(b,0.)
        t=np.maximum(a,0.)*np.maximum(-b,0.)
        return (avg(a*b)-z,avg(np.sign(left)*np.sign(y)*common),avg(x-t),
                z,avg(common),avg(x+t))
    original=measures(right)
    placebo=measures(moved)
    vals=np.stack([v for k in range(3) for v in (original[k],placebo[k],original[3+k])],1)
    donors=yes.reshape(17,16).sum(1)
    lengths=(yes*size).reshape(17,16).sum(1)
    means=(vals*yes[:,None]).reshape(17,16,9).sum(1)/np.maximum(donors[:,None],1)
    if abs(np.sum(means[:,6]*donors))>1.e-10 or np.max(abs(means))>1.+1.e-12:
        raise ArithmeticError('symmetry or bounds')
    result=np.column_stack((donors,lengths,donors>0,np.zeros((17,2)),means))
    if not np.isfinite(result).all():
        raise ArithmeticError('nonfinite')
    return result


def features(panel,axis,slots,names,days):
    if len(names)!=17 or len(axis)!=len(slots) or (np.diff(axis).astype(int)<=0).any():
        raise ValueError('axis')
    result=np.zeros((len(days),17,14))
    for j,k in enumerate(axis.searchsorted(days)):
        if k>=23:
            result[j]=frame(slots[k-23:k])
    return result


def summary(tag,yr,names,days,x):
    for year in range(2015,yr+1):
        a=x[days.astype('datetime64[Y]')==np.datetime64(str(year))]
        for name,rows in zip(names,a.transpose(1,0,2)):
            signals={}
            for i,y in enumerate(rows[:,5:].T):
                signals[f'x{i}_sum']=y.sum()
                signals[f'x{i}_sq']=(y*y).sum()
            c=np.ascontiguousarray(rows[:,:3],dtype='<i4')
            yield dict(branch=tag,year=year,ticker=name,requests=len(c),ready=c[:,2].sum(),
                       donors=c[:,0].sum(),matches=c[:,1].sum(),single=(c[:,0]==1).sum(),
                       sha256=sha256(c.tobytes()).hexdigest(),**signals)


def issue(key,names,archive,cut,x,base,out):
    forecast,params,_,means=solver.apply(archive,cut,x,base,[x[:1],x[:-1]])
    for row in params:
        row['rule']=ALIAS[row['rule']]
        out['params'].append(dict(**key,**row))
    for row in means:
        row['ticker']=names[row['ticker']]
        out['centers'].append(dict(**key,**row))
    prices={name:forecast[k] for k,name in ALIAS.items()}
    return prices
