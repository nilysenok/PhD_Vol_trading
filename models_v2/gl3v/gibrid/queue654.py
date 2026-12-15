"""K657. Estimate shape at fixed daily scale using adjacent observations in log RV."""
import numpy as np
from .screen591 import source
from .joint614 import BREAK
from .queue650 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    split,ready,sample,merged,prepare,apply,contrast,cosine,pack19)


def panel_data(end):
    panel=source(end)
    names=sorted(panel.ticker.unique())
    rv,jump=[panel.pivot(index='date',columns='ticker',values=x)[names]
             for x in ('rv','jump')]
    return panel,rv.index.to_numpy('datetime64[D]'),np.stack([rv,jump],axis=2)


def forms(axis,raw,names):
    rv,j=raw[:,:,0],raw[:,:,1]
    if (np.isinf(raw).any() or (raw<0.).any() or (j>rv).any()
            or np.any(np.isnan(j)!=np.isnan(rv))):
        raise ValueError('input')
    use=(np.isfinite(rv)&(rv>0.)).all(axis=1)
    if 'IRAO' in names:
        use &= axis!=BREAK
    h=np.divide(j,rv,out=np.zeros_like(j),where=use[:,None])
    peer=(h.sum(axis=1,keepdims=True)-h)/16.
    valid=np.zeros_like(use)
    valid[1:]=use[1:]&use[:-1]
    lag=np.zeros_like(h)
    lag[1:]=h[:-1]
    return np.log(np.where(use[:,None],rv,1.)),np.stack((h,h*peer,h*lag),axis=2),valid


def match(logs,form,d,ix):
    gap=logs[ix]-logs[d]
    lo=np.where(gap< -1.e-12,-gap,np.inf)
    hi=np.where(gap> 1.e-12,gap,np.inf)
    names=np.arange(17)
    l=len(ix)-1-np.argmin(lo[::-1],axis=0)
    u=len(ix)-1-np.argmin(hi[::-1],axis=0)
    a=lo[l,names]
    b=hi[u,names]
    valid=np.isfinite(a)&np.isfinite(b)
    a=np.where(valid,a,0.)
    b=np.where(valid,b,0.)
    w=a/np.where(valid,a+b,1.)
    if np.any(valid&((w<=0.)|(w>=1.))):
        raise ArithmeticError('weights')
    np.testing.assert_allclose(((1.-w)*logs[ix[l],names]+w*logs[ix[u],names])[valid],
                               logs[d,valid],atol=1.e-12,rtol=1.e-12)
    def mix(k):
        left=form[ix[(l+k)%len(ix)],names]
        right=form[ix[(u+k)%len(ix)],names]
        return left*(1.-w[:,None])+right*w[:,None]
    interp=mix(0)
    delta=logs[d]-logs[ix].mean(axis=0)
    x=np.stack((form[d]-interp,form[d]-mix(1),form[d],
        form[d]-form[ix].mean(axis=0),interp,np.broadcast_to(delta[:,None],(17,3))),axis=2)
    x[~valid]=0.
    return x,valid,ix[l],ix[u],w,a,b


def signals(axis,raw,names,days,cut,h):
    if (axis[1:]<=axis[:-1]).any() or cut>days[0]:
        raise ValueError('calendar')
    stop=axis.searchsorted(days[-1])
    logs,form,valid=forms(axis[:stop],raw[:stop],names)
    pool=np.flatnonzero(valid)
    positions=axis.searchsorted(days)-1
    aligned=np.full(len(days),np.datetime64('NaT','D'))
    out=np.zeros((len(days),17,62))
    spans=np.zeros((len(days),17,8))
    for k,d in enumerate(positions):
        if d<0:
            continue
        aligned[k]=axis[d]
        end=pool.searchsorted(d-1)
        ix=pool[max(0,end-22):end]
        spans[k,:,:2]=[len(ix),int(valid[d])]
        if len(ix)!=22 or not valid[d]:
            continue
        if not (ix[-1]<=d-2 and axis[d]<days[k]):
            raise ValueError('overlap')
        x,use,l,u,w,a,b=match(logs,form,d,ix)
        spans[k,use,2:]=np.stack((l,u,w,a,b,use),axis=1)[use]
        for j in range(3):
            start=26+12*j
            out[k,:,start:start+6]=x[:,j]
            out[k,:,start+6:start+12]=use[:,None]
    return out,aligned,spans,None


def extract(axis,raw,names,days,cut,h):
    result=signals(axis,raw,names,days,cut,h)
    for n in (1,len(days)):
        stop=axis.searchsorted(days[n-1])
        old=signals(axis[:stop],raw[:stop],names,days[:n],cut,h)
        for actual,previous in zip(result[:3],old[:3]):
            np.testing.assert_array_equal(actual[:n],previous)
    return result


def describe(tag,block,names,days,axis,spans):
    for s,record in zip(days,spans):
        for ticker,(n,complete,l,u,w,a,b,good) in zip(names,record):
            yield dict(branch=tag,block=block,s=str(s),ticker=ticker,n=int(n),
                       complete=int(complete),lower=str(axis[int(l)]) if good else '',
                       upper=str(axis[int(u)]) if good else '',w=w,distL=a,distU=b,ready=int(good))
