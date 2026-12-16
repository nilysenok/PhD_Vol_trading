"""K827. A bounded block step for a date-profiled loss."""
import numpy as np
from . import queue821 as old

RULES='QXS'

def center(x,ok):
    n=ok.sum(1)
    mean=np.sum(np.where(ok[:,:,None],x,0.),axis=1)/np.maximum(n,1)[:,None]
    use=ok&(n>=10)[:,None]
    return np.where(use[:,:,None],(x-mean[:,None,:])/2,0.),use


def transform(a,x,ok):
    out=np.zeros((*ok.shape,3))
    if len(a)>=22:
        _,out=old.design(a,x)
        out=out.clip(-1,1)
        out[~ok]=0.
    return out


def fit(x,i,r,v,active):
    take=active[i]
    dates=np.unique(v[take])
    groups=[np.flatnonzero(take&(v==day)) for day in dates]
    groups=[g for g in groups if len(g)>=10]
    gradient=np.zeros((17,3));curvature=22.*active.astype(float)
    counts=np.zeros(17,int)
    for g in groups:
        assert len(np.unique(i[g]))==len(g)
        weights=r[g]/r[g].mean()
        np.add.at(gradient,i[g],x[g]*(weights-1)[:,None])
        np.add.at(curvature,i[g],np.e*(weights*(x[g]**2).sum(1)))
        np.add.at(counts,i[g],1)
    beta=gradient/np.maximum(curvature,1)[:,None]
    beta/=np.maximum(1,2*abs(beta).sum(1))[:,None]
    delta=11*(beta**2).sum()
    for g in groups:
        b=np.sum(x[g]*beta[i[g]],1)
        assert abs(b).max()<=.5+1.e-11
        weight=r[g]/r[g].sum()
        delta+=len(g)*np.log1p(np.sum(weight*np.expm1(-b)))+b.sum()
    bound=np.sum(-gradient*beta+curvature[:,None]*beta**2/2)
    assert delta<=bound+1.e-10*max(1.,abs(bound)) and bound<=1.e-10
    return curvature,beta,counts,len(groups),delta,bound


def issue(f,x,ok,beta):
    centered,use=center(x,ok)
    output={}
    for key,z,b in zip('QX',[x,centered],beta):
        shift=np.sum(z*b[None],axis=2)
        shift=np.where(use,shift,0.)
        assert abs(shift).max()<=.5+1.e-11
        output[key]=f*np.exp(shift)
    total=np.where(use,f,0.).sum(1)
    qtotal=np.where(use,output['Q'],0.).sum(1)
    factor=np.divide(total,qtotal,out=np.ones_like(total),where=qtotal>0)
    output['S']=np.where(use,output['Q']*factor[:,None],f)
    assert np.allclose(np.where(use,output['S'],0.).sum(1),total,rtol=1.e-11,atol=0.)
    assert abs(np.log(output['S']/f)).max()<=1.+1.e-11
    assert all(np.isfinite(g).all() and (g>0).all() for g in output.values())
    return output
