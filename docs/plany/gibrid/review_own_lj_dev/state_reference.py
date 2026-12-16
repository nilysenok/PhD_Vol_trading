"""Independent scalar XP fit/filter/forecast reference; caller owns raw gate."""
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.special import roots_hermitenorm,wrightomega

PHI=np.exp(-.2)
LAGS=(1,5,22,44)
NODES,WEIGHTS=roots_hermitenorm(21)


def moments(x):
    good=np.isfinite(x)&(x>0)
    logged=np.log(np.where(good,x,1.))
    answer=[]
    for lag in LAGS:
        starts=[j for j in range(len(x)-lag) if good[j:j+lag+1].all()]
        separated=0;next_start=0
        for j in starts:
            if j>=next_start:separated+=1;next_start=j+lag+1
        delta=np.array([logged[j+lag]-logged[j] for j in starts])
        answer.append([len(delta),separated,delta.var() if len(delta)>1 else np.nan])
    return np.array(answer)


def fit(series):
    stats=np.stack([moments(x) for x in series]);active=np.min(stats[:,:,0],axis=1)>=2
    lag=np.array(LAGS);design=np.column_stack([lag,2*(1-PHI**lag),np.full(4,2)])
    individual=np.zeros((len(series),3))
    for j in np.flatnonzero(active):individual[j]=nnls(design,stats[j,:,2])[0]
    group=individual[active].mean(axis=0) if active.any() else np.zeros(3)
    inherited=individual.copy();inherited[~active]=group
    mass=stats[:,-1,1]*active;rate=mass/(mass+6)
    params=[]
    for j in range(len(series)):
        other=active.copy();other[j]=False
        peer=individual[other].mean(axis=0) if other.any() else group
        params.append(rate[j]*inherited[j]+(1-rate[j])*peer)
    return stats,np.array(params),rate


def update(state,q,v,observed):
    l,z,ll,lz,zz=state
    l-=q/2;z*=PHI;ll+=q;lz*=PHI;zz=PHI*PHI*zz+(1-PHI*PHI)*v
    location=l+z-v/2;variance=ll+2*lz+zz
    posterior_mean=location;posterior_var=variance
    if observed==0:posterior_mean-=variance
    elif variance>0 and observed>0:
        omega=wrightomega(np.log(variance)+np.log(observed)+variance-location)
        center=location-variance+omega
        delta=np.sqrt(variance/(1+omega))*NODES
        logmass=np.log(WEIGHTS)+omega/variance*(delta*delta/2-delta-np.expm1(-delta))
        mass=np.exp(logmass-logmass.max());mass/=mass.sum()
        offset=np.sum(delta*mass)
        posterior_mean=center+offset;posterior_var=np.sum((delta-offset)**2*mass)
    denom=variance if variance else 1
    gain_l=(ll+lz)/denom;gain_z=(zz+lz)/denom
    change_mean=posterior_mean-location;change_var=posterior_var-variance
    return np.array([l+gain_l*change_mean,z+gain_z*change_mean,
                     ll+gain_l**2*change_var,lz+gain_l*gain_z*change_var,zz+gain_z**2*change_var])


def block(frame,names,cut,end):
    series=[];axes=[];past=[]
    for name in names:
        own=frame[(frame.ticker==name)&(frame.date<=pd.Timestamp(end))]
        d=own.date.to_numpy('datetime64[D]');x=own.rv.to_numpy().copy()
        if name=='IRAO':x[d==np.datetime64('2015-01-20')]=np.nan
        axes.append(d);series.append(x);past.append(x[d<cut])
    stats,parameters,rate=fit(past);result=[]
    for j,x in enumerate(series):
        positive=np.flatnonzero(past[j]>0)[:22];assert len(positive)==22
        start=positive[-1]+1;q,v=parameters[j,:2]
        initial=np.array([np.log(past[j][positive].mean())-1/44,0,1/22,0,v])
        path=[initial]
        for observed in x[start:]:path.append(update(path[-1].copy(),q,v,observed))
        result.append((axes[j][start:],np.stack(path).T))
    return stats,parameters,rate,result


def forecast(path,v,origins,h):
    days,states=path;where=days.searchsorted(origins);l,z,ll,lz,zz=states[:,where]
    weight=PHI**(h+1)
    return np.exp(l+ll/2+weight*(z+lz)+weight**2*(zz-v)/2)
