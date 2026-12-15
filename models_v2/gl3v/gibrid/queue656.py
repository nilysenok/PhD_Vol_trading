"""K659. Matched pair slots with fixed marginal counts within each segment."""
import numpy as np
from .queue646 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    split,ready,sample,merged,prepare,apply,contrast,cosine,panel_data)
from .queue650 import pack19


def marks(x):
    if np.isinf(x).any() or x.shape[1:]!=(17,51):
        raise ValueError('input')
    seen=np.isfinite(x)
    r=np.where(seen,x,0.)
    n=(r!=0.).sum(axis=2)
    order=np.argsort(-abs(r),axis=2,kind='stable')
    rank=np.argsort(order,axis=2)
    peak=rank<((n+3)//4)[:,:,None]
    return seen,r,peak


def segment(x,y,ok):
    # x,y are triples of marks by name and slot. The next valid slot
    # can be different for every pair of names.
    valid=ok[:,:,None,:]&ok[:,None,:,:]
    count=valid.sum(axis=3)
    valid &= (count>=2)[:,:,:,None]
    count=np.where(count>=2,count,0)
    width=valid.shape[-1]
    here=np.where(valid,np.arange(width),width)
    ix=np.minimum.accumulate(here[:,:,:,::-1],axis=3)[:,:,:,::-1]
    nxt=np.roll(ix,-1,axis=3)
    nxt=np.where(nxt==width,ix[:,:,:,:1],nxt)
    nxt=np.where(valid,nxt,0)
    table=[]
    for a,b in zip(x,y):
        left=a[:,:,None,:]*valid
        right=b[:,None,:,:]*valid
        cross=(left*right).sum(axis=-1)
        fake=(left*np.take_along_axis(right,nxt,axis=-1)).sum(axis=-1)
        table.append(np.stack((left.sum(axis=-1),right.sum(axis=-1),cross,fake),axis=-1))
    ids=np.arange(17)
    count[:,ids,ids]=0
    data=np.stack(table,axis=3)
    data[:,ids,ids]=0
    return count,data


def measure(raw):
    seen,r,peak=marks(raw)
    sign=np.sign(r).astype(int)
    a=peak.astype(int)
    ns=[]
    records=[]
    for start in range(0,51,17):
        i=slice(start,start+16)
        j=slice(start+1,start+17)
        ok=seen[:,:,i]&seen[:,:,j]
        hi=a[:,:,i]
        direction=hi*sign[:,:,i]
        reversal=hi*(sign[:,:,i]*sign[:,:,j]<0)
        n,b=segment((hi,direction,reversal),(hi,direction,hi),ok)
        ns.append(n)
        records.append(b)
    m=np.stack(ns)
    ca,cb,p,l=np.moveaxis(np.stack(records),-1,0)
    q=ca*cb/np.maximum(m[...,None],1)
    global_q=ca.sum(axis=0)*cb.sum(axis=0)/np.maximum(m.sum(axis=0)[...,None],1)
    calc=np.stack(((p-q).sum(axis=0),(l-q).sum(axis=0),p.sum(axis=0),
                   p.sum(axis=0)-global_q,q.sum(axis=0),ca.sum(axis=0)),axis=-1)
    np.testing.assert_allclose(calc[...,0]+calc[...,4],calc[...,2],atol=1.e-12)
    np.testing.assert_allclose(calc[:,:,:,:2,0],calc.swapaxes(1,2)[:,:,:,:2,0],atol=1.e-12)
    partners=(m.sum(axis=0)>0).sum(axis=2)
    positions=m.sum(axis=(0,3))
    parts=(m>0).sum(axis=(0,3))
    ready=partners>=8
    value=calc.sum(axis=2)/np.maximum(positions,1)[:,:,None,None]
    value[~ready]=0.
    out=np.zeros((*ready.shape,62))
    for j in range(3):
        start=26+12*j
        out[:,:,start:start+6]=value[:,:,j]
        out[:,:,start+6:start+12]=ready[:,:,None]
    info=np.stack((seen.sum(axis=2),(r!=0.).sum(axis=2),peak.sum(axis=2),
                   partners,positions,parts,ready),axis=2)
    return out,info


def signals(axis,raw,names,days,cut,h):
    if (axis[1:]<=axis[:-1]).any() or cut>days[0]:
        raise ValueError('calendar')
    j=axis.searchsorted(days)-1
    aligned=np.full(len(j),np.datetime64('NaT','D'))
    arr=np.full((len(j),17,51),np.nan)
    aligned[j>=0]=axis[j[j>=0]]
    arr[j>=0]=raw[j[j>=0]]
    if np.any(aligned>=days):
        raise ValueError('time')
    out,info=[np.concatenate(values) for values in
        zip(*(measure(arr[k:k+32]) for k in range(0,len(arr),32)))]
    return out,aligned,info,None


def extract(axis,raw,names,days,cut,h):
    result=signals(axis,raw,names,days,cut,h)
    for n in (1,len(days)):
        stop=axis.searchsorted(days[n-1])
        old=signals(axis[:stop],raw[:stop],names,days[:n],cut,h)
        for actual,previous in zip(result[:3],old[:3]):
            np.testing.assert_array_equal(actual[:n],previous)
    return result


def describe(tag,block,names,days,axis,spans):
    fields='seen nonzero peaks partners positions segments ready'.split()
    for s,record in zip(days,spans):
        for ticker,values in zip(names,record):
            yield dict(branch=tag,block=block,s=str(s),ticker=ticker,**dict(zip(fields,values)))
