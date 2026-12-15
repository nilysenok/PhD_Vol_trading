"""K681. Confirming a broad move in two disjoint groups."""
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


def segment(a,b,seen):
    ok=seen&(seen.sum(-1,keepdims=True)>=2)
    width=seen.shape[-1]
    here=np.where(ok,np.arange(width),width)
    ix=np.minimum.accumulate(here[...,::-1],axis=-1)[...,::-1]
    nxt=np.roll(ix,-1,axis=-1)
    nxt=np.where(nxt==width,ix[...,:1],nxt)
    nxt=np.where(ok,nxt,0)
    left=a*ok[...,None,:]
    right=b*ok[...,None,:]
    shifted=np.take_along_axis(right,nxt[...,None,:],axis=-1)
    return ok,np.stack([left.sum(-1),right.sum(-1),(left*right).sum(-1),
                        (left*shifted).sum(-1)],axis=-1)


def measure(raw):
    seen,r,peak=marks(raw)
    ids=np.arange(17)
    donors=np.stack([ids[ids!=i] for i in ids])
    def side(idx):
        have=seen[:,idx,:].sum(2)>=4
        broad=peak[:,idx,:].sum(2)>=2
        sign=np.sign((np.sign(r)*peak)[:,idx,:].sum(2)).astype(int)
        return have,broad.astype(int),broad*sign
    l,x,s=side(donors[:,::2])
    h,y,t=side(donors[:,1::2])
    a=np.stack([x,s,peak.astype(int)],axis=-2)
    b=np.stack([y,t,x*y],axis=-2)
    eligible=seen&l&h
    rows=[]
    for start in range(0,51,17):
        part=slice(start,start+17)
        rows.append(segment(a[...,part],b[...,part],eligible[...,part]))
    use=np.concatenate([v[0] for v in rows],axis=-1)
    counts=np.stack([v[0].sum(-1) for v in rows])
    sa,sb,p,fake=np.moveaxis(np.stack([v[1] for v in rows]),-1,0)
    positions=use.sum(-1)
    denom=np.maximum(positions,1)[...,None]
    expected=sa*sb/np.maximum(counts[...,None],1)
    pool=sa.sum(0)*sb.sum(0)/denom
    stats=np.stack([(p-expected).sum(0),(fake-expected).sum(0),p.sum(0),
                    p.sum(0)-pool,expected.sum(0),.5*(sa+sb).sum(0)],-1)/denom[...,None]
    np.testing.assert_allclose(stats[...,0]+stats[...,4],stats[...,2],rtol=0.,atol=1.e-12)
    out=np.zeros((*positions.shape,62))
    ready=positions>0
    for j in range(3):
        at=26+12*j
        out[:,:,at:at+6]=stats[:,:,j]
        out[:,:,at+6:at+12]=ready[:,:,None]
    info=np.stack([seen.sum(-1),(r!=0.).sum(-1),peak.sum(-1),eligible.sum(-1),
                   positions,(counts>0).sum(0),(use*x).sum(-1),(use*y).sum(-1),
                   (use*x*y).sum(-1),(use*x*y*peak).sum(-1),ready],axis=-1)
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
    fields='seen nonzero peaks available positions segments left right broad own ready'.split()
    for s,record in zip(days,spans):
        for ticker,values in zip(names,record):
            yield dict(branch=tag,block=block,s=str(s),ticker=ticker,**dict(zip(fields,values)))
