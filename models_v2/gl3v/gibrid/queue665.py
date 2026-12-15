"""K668. Convolution over new common entries and limited personal spells."""
from functools import lru_cache
import numpy as np
from . import queue664 as episode
from .screen591 import source
from .queue660 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    BREAK,split,ready,sample,merged,prepare,apply,contrast,cosine,pack19)


def states(panel,axis,names):
    i=episode.indicators(panel,axis,names)
    b=episode.breadth(i)
    return np.where((i>=0)&(b>=0),2*b+i,-1)


def fit(x):
    first,last=x[:-1],x[1:]
    valid=(first>=0)&(last>=0)
    k,j=np.where(valid)
    counts=np.zeros((17,4,4),int)
    np.add.at(counts,(j,first[k,j],last[k,j]),1)
    total=counts.sum(axis=0)
    pop=(1.+total)/(4.+total.sum(axis=-1,keepdims=True))
    personal=(counts+22.*pop)/(counts.sum(axis=2,keepdims=True)+22.)
    return counts,pop,personal


def product(a,b):
    return np.sum(a[...,None]*b,axis=-2)


def expected(o):
    n=len(o)-1
    pmf=o[:-1]-o[1:]
    k=np.r_[np.cumsum((pmf/np.arange(1,n+1))[::-1])[::-1],0.]
    if pmf.min() < -1.e-13 or abs(k.sum()-1.)>1.e-12:
        raise ValueError('duration')
    return k


def kernels(p,n=44):
    W=p[::2,::2].copy()
    F=p[::2,1::2].copy()
    C=p[1::2,1::2].copy()
    a=np.array([0.,1.])
    v=b=u=a
    onset=np.zeros(n+1)
    free=onset.copy()
    o=onset.copy()
    for matrix in (W,F,C):
        matrix[0,1]=0.
    for l in range(n):
        o[l]=v.sum()
        v=product(v,C)
        onset[l+1]=product(b,F).sum()
        b=product(b,W)
        free[l+1]=product(u,p[::2,1::2]).sum()
        u=product(u,p[::2,::2])
    if not (0.<onset.sum()<=1.+1.e-12 and 0.<free.sum()<=1.+1.e-12):
        raise ValueError('start')
    lo,hi=0.,1.
    idx=np.arange(n)
    for _ in range(64):
        mid=(lo+hi)*.5
        if np.sum(np.power(mid,idx))<o.sum():
            lo=mid
        else:
            hi=mid
    geo=np.r_[np.power((hi+lo)*.5,idx),0.]
    if abs(o.sum()-geo.sum())>1.e-12:
        raise ValueError('geometric')
    return dict(p=onset,p_free=free,o=o,K=expected(o),M=o/o.sum(),Kgeo=expected(geo))


def entries(p,H):
    dist=np.eye(4)
    draws=[]
    for _ in range(H):
        draws.append(product(dist[:,:2],p[:2,2:]))
        dist=product(dist,p)
    return np.array(draws).transpose(2,1,0),dist


def levels(p,n,pop,s,prior,H):
    (u,c),dist=entries(p,H)
    e=u+c
    rho=s['p'].sum()
    def conv(v,k):
        return np.sum(v[:,::-1]*k[:H],axis=1)
    def mass(k):
        return k*(rho/k.sum())
    pool=n[:2,2:]+22.*pop[:2,2:]
    pi=p[:2,3]/p[:2,2:].sum(axis=-1)
    out=np.column_stack((conv(u,s['p']),conv(u,mass(prior['p'])),conv(u,mass(s['p_free'])),
                         u[:,-2]*rho,u[:,:-1].sum(axis=1)*(rho/(len(s['p'])-1)),u[:,-1],
                         *(conv(c,k) for k in (s['K'],prior['K'],s['M'],s['o'],s['Kgeo'])),
                         c[:,-1],c[:,-1],e[:,-1]*(pool[:,1].sum()/pool.sum()),dist[:,3],
                         c[:,0],c[:,-2],e[:,-1],e[:,-1]*pi[0],e[:,-1]*pi[1]))
    if not np.isfinite(out).all() or out.min() < -1.e-13 or out.max()>1.+1.e-12:
        raise ValueError('probability')
    np.testing.assert_allclose(dist.sum(axis=1),1.,atol=1.e-12,rtol=0.)
    return out


class History:
    def __init__(self,panel,axis,names):
        self.panel,self.axis,self.names=panel,axis,names
        self.x=states(panel,axis,names)
        self.cache={}

    def block(self,cut,days):
        if cut not in self.cache:
            def check(stop):
                before=self.axis<stop
                truncated=self.panel.loc[self.panel.date<stop].copy()
                s=states(truncated,self.axis[before],self.names)
                np.testing.assert_array_equal(s,self.x[before])
                return s
            counts,pop,personal=fit(check(cut))
            check(days[0])
            check(days[-1])
            base=kernels(pop)
            allk=[kernels(p) for p in personal]
            self.cache[cut]=(counts,pop,personal,base,allk)
        return self.cache[cut]


@lru_cache(maxsize=2)
def panel_data(end):
    panel=source(end)
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    return panel,axis,History(panel,axis,sorted(panel.ticker.unique()))


def extract(axis,raw,names,days,cut,h):
    ix=axis.searchsorted(days)-1
    if (ix<0).any() or (axis[ix]>=days).any() or days[0]<cut or names!=raw.names:
        raise ValueError('history')
    fit0=raw.block(cut,days)
    counts,pop,personal,base,allk=fit0
    values=np.array([levels(p,n,pop,a,base,h+1) for p,n,a in zip(personal,counts,allk)])
    state=raw.x[ix]
    ok=state>=0
    signals=values[np.arange(17),np.maximum(0,state)]
    x=np.zeros((*ok.shape,62))
    for j in range(3):
        k=26+12*j
        x[ok,k:k+6]=signals[ok,j*6:j*6+6]
        x[ok,k+6:k+12]=1.
    return x,axis[ix],state,(fit0,values)


def describe(tag,block,names,days,axis,net):
    for s,record in zip(days,net):
        for ticker,v in zip(names,record):
            yield dict(branch=tag,block=block,s=str(s),ticker=ticker,x=v,ready=int(v>=0))


def details(out,key,names,meta):
    (counts,pop,personal,base,allk),values=meta
    for i,name in enumerate(names):
        for x,v in enumerate(values[i]):
            out['levels'].append(dict(**key,ticker=name,x=x,**dict(zip((*MODELS,'t','t1'),v))))
        if key['h']==1:
            k=dict(branch=key['branch'],block=key['block'],ticker=name)
            for u in range(4):
                for v in range(4):
                    out['transitions'].append(dict(**k,i=u,j=v,N=counts[i,u,v],P=personal[i,u,v],P0=pop[u,v]))
            for l in range(45):
                row={a:z[l] for a,z in allk[i].items()}
                out['kernels'].append(dict(**k,l=l,**row,p0=base['p'][l],K0=base['K'][l]))
