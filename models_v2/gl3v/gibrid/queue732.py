"""K735. Same endpoints, alternate pairings, no use of forecast labels."""
from itertools import product
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from . import parts522,flow530,queue636
from .screen591 import ROOT,source

SIGNS=np.array(list(product([-1.,1.],repeat=4)))
FIELDS='N n l R raw bg neg soft Z cross same'.split()
FOUR=np.arange(0,40,12)


def grid(axis,frame):
    clock=frame.timestamp
    m=(clock-clock.dt.normalize())/pd.Timedelta(minutes=1)
    use=m.between(600,1100)
    k=m[use].to_numpy()
    idx=pd.DatetimeIndex(axis).get_indexer(clock[use].dt.normalize())
    if (k%10).any() or (idx<0).any() or clock.duplicated().any() or not clock.is_monotonic_increasing:
        raise ValueError('grid')
    close=frame.close.to_numpy()
    if not (np.isfinite(close)&(close>0)).all():
        raise ValueError('price')
    out=np.full((len(axis),51),np.nan)
    out[idx,((k-600)/10).astype(int)]=close[use.to_numpy()]
    return out


def inputs(end):
    if end not in ('2016-12-31','2018-12-31'):
        raise ValueError('scope')
    panel=source(end)
    names=sorted(panel.ticker.unique())
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    ref=pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref=ref[ref.source_id.eq('S02')].set_index(['block','ticker'])
    sums=pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    values=[]
    for name in names:
        bars=flow530.read(name,end,ref)
        row=sums.loc[end,name]
        if len(bars)!=row.rows or parts522.digest(bars)!=row.sha256:
            raise ValueError('source S02')
        check=parts522.read(name,end)
        for k in ('timestamp','close'):
            np.testing.assert_array_equal(bars[k].to_numpy(),check[k].to_numpy())
        values.append(grid(axis,bars))
    return panel,names,axis,queue636.mask(axis,names,panel,np.stack(values,1))


def div(x,y):
    return np.divide(x,y,out=np.zeros_like(x),where=y>0)


def pairing(r):
    a,b,c,f=np.moveaxis(r,-1,0)
    J=a*b+c*f
    G=a*c+b*f
    K=a*f+b*c
    Q=a*a+b*b+c*c+f*f
    N=.25*(G+K)-.5*J
    n=div(2*N,Q)
    l=div(G-K,Q)
    if (n>0.5+1.e-12).any() or (n < -1-1.e-12).any() or (abs(l)>1+1.e-12).any():
        raise ValueError('bound')
    return N,n,l,Q


def moments(r):
    N,n,l,Q=pairing(r)
    _,sign_n,sign_l,_=pairing(r[...,None,:]*SIGNS)
    np.testing.assert_allclose(sign_n.mean(-1),0.,atol=1.e-13)
    np.testing.assert_allclose(sign_l.mean(-1),0.,atol=1.e-13)
    pos=np.maximum(n,0)
    bg=np.maximum(sign_n,0).mean(-1)
    neg=np.maximum(-n,0)-np.maximum(-sign_n,0).mean(-1)
    soft=np.maximum(l,0)-np.maximum(sign_l,0).mean(-1)
    return N,n,l,Q,pos,bg,neg,soft


def windows(c):
    all6=sliding_window_view(np.isfinite(c),6,axis=-1).all(-1).sum(-1)
    tw=sliding_window_view(c,12,axis=-1)
    present=np.isfinite(tw).all(-1)
    size=present.sum(axis=1,keepdims=True)-present.astype(int)
    ok=present&(size>=8)
    bits=1<<np.arange(17)[None,:,None]
    donors=np.where(ok,(bits*present).sum(1,keepdims=True)-bits,0).astype('<u4')
    steps=np.array([[1,2,4,5],[7,8,10,11]])
    u=np.where(present[...,None,None],tw[...,steps],1.)
    v=np.where(present[...,None,None],tw[...,steps-1],1.)
    r=np.log(u/v)
    N,n,l,Q,pos,bg,neg,soft=moments(r)
    total=np.zeros_like(r)
    sq=r*r
    sqloo=np.zeros_like(sq)
    for i in range(17):
        total[:,i]=np.sum(r[:,np.arange(17)!=i],axis=1)
        sqloo[:,i]=np.sum(sq[:,np.arange(17)!=i],axis=1)
    denominator=sqloo.sum(-1)
    t=div((total*total-sqloo).sum(-1),denominator*(size[...,None]-1))
    if ((t>1+1.e-10)&ok[...,None]).any() or ((t< -1./np.maximum(size[...,None]-1,1)-1.e-10)&ok[...,None]).any():
        raise ValueError('market bound')
    same=(n*t).mean(-1)
    cross=(n*t[...,::-1]).mean(-1)
    repeat=lambda x:x[...,0]*x[...,1]
    core=np.stack([N.mean(-1),n.mean(-1),l.mean(-1),repeat(pos-bg),repeat(pos),
                   repeat(bg),repeat(neg),repeat(soft),cross-same,cross,same],-1)
    zeroQ=((Q==0)&ok[...,None]).sum((-1,-2))
    zeroE=((denominator==0)&ok[...,None]).sum((-1,-2))
    def avg(keep):
        count=keep.sum(-1)
        return div((core*keep[...,None]).sum(-2),count[...,None])
    chosen=np.zeros_like(ok)
    chosen[...,FOUR]=ok[...,FOUR]
    stats=np.stack([all6,present.sum(-1),ok.sum(-1),zeroQ,zeroE,chosen.sum(-1)],axis=-1)
    return stats,donors,avg(ok),avg(chosen)


def calendar(panel,names,axis,days):
    q=np.full((len(days),17),-1)
    for j,key in enumerate(names):
        clock=panel.loc[panel.ticker==key,'date'].to_numpy('datetime64[D]')
        pos=clock.searchsorted(days)-1
        found=pos>=0
        stamp=clock[pos[found]]
        if (stamp>=days[found]).any():
            raise ValueError('future')
        q[found,j]=axis.searchsorted(stamp)
        np.testing.assert_array_equal(axis[q[found,j]],stamp)
    return q


def snapshot(c,idx):
    # Process only grid dates actually requested. No fitting across days.
    distinct,rev=np.unique(idx.ravel(),return_inverse=True)
    data=c[np.maximum(distinct,0)].copy()
    data[distinct<0]=np.nan
    chunks=[windows(data[i:i+10]) for i in range(0,len(data),10)]
    return [np.concatenate(part,axis=0)[rev.reshape(idx.shape),np.arange(17)]
            for part in zip(*chunks)]
