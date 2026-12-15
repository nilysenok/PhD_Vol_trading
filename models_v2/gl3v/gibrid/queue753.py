"""K756. A fixed civil calendar. Neither market hours nor future trading dates."""
from datetime import date,timedelta
from functools import lru_cache
import numpy as np
from . import queue744 as c

EPOCH=date(1970,1,1)
PHASES='PHN'


@lru_cache(None)
def calendar(first,last):
    H=set()
    for year in range(first-1,last+2):
        for m,d in ((1,1),(7,4),(11,11),(12,25)):
            t=date(year,m,d)
            H.add(t+timedelta(days={5:-1,6:1}.get(t.weekday(),0)))
        for m,k,wd in [(1,3,0),(2,3,0),(9,1,0),(10,2,0),(11,4,3)]:
            t=date(year,m,1)
            H.add(t+timedelta(days=7*(k-1)+(wd-t.weekday())%7))
        t=date(year,5,31)
        H.add(t-timedelta(days=t.weekday()))
    def move(t,step):
        while t in H or t.weekday()>=5:
            t+=timedelta(days=step)
        return t
    sets=[{move(t,-1) for t in H},H,{move(t,1) for t in H}]
    return tuple(sorted((t-EPOCH).days for t in group) for group in sets)


def flags(grid):
    groups=calendar((EPOCH+timedelta(days=int(grid.min()))).year,
                    (EPOCH+timedelta(days=int(grid.max()))).year)
    return np.stack([np.isin(grid,dates) for dates in groups],axis=-1)


def spread(p,horizons):
    n,D=p.shape
    counts=np.zeros((n,max(horizons)))
    counts[:,0]=1.
    law={h:np.zeros_like(p,dtype=float) for h in horizons}
    for j in range(D):
        move=counts*p[:,j,None]
        for h in horizons:
            law[h][:,j]=move[:,h-1]
        counts*=1-p[:,j,None]
        counts[:,1:]+=move[:,:-1]
    return {h:(law[h],counts[:,:h].sum(1)) for h in horizons}


def grid_probs(old,s,cut,personal=True):
    share,_,freq=c.laws(old,cut)
    grid=s[:,None]+np.arange(1,67)
    cells=c.cell(grid)
    target=np.cumsum(cells<5,axis=1)
    cache={}
    for i,ratio in enumerate(share):
        key=ratio if personal else 1.
        if key not in cache:
            laws=spread(key*freq[cells],c.H)
            for h,(p,tail) in laws.items():
                k=(target==h).argmax(1)
                assert (target[np.arange(len(s)),k]==h).all()
                p[np.arange(len(s)),k]+=tail
                assert (p>=0).all() and abs(p.sum(1)-1).max()<1.e-12
            cache[key]=laws
        yield cache[key]


def design(days,s,cut):
    old=[x[x<cut] for x in days]
    grid=s[:,None]+np.arange(1,67)
    tags=flags(grid)
    base=np.concatenate([np.eye(7)[c.weekday(grid)],np.eye(12)[c.month(grid).astype(int)%12]],axis=2)
    laws=list(grid_probs(old,s,cut))
    other,_=c.issue(days,s,cut)
    for h in c.H:
        prob=np.stack([a[h][0] for a in laws],axis=1)
        tail=max(a[h][1].max() for a in laws)
        mass=np.einsum('ntk,nkj->ntj',prob,tags)
        overlap=np.einsum('ntk,nk->nt',prob,tags.sum(2)>1)
        W=np.einsum('ntk,nkj->ntj',prob,base)
        mark=other[h][:,4,:,:,1::2].sum(-1).transpose(1,2,0)
        fri=(c.weekday(grid)==4)&(c.day(grid)<=7)
        np.testing.assert_allclose(mark[:,:,2],np.einsum('ntk,nk->nt',prob,fri),rtol=0.,atol=1.e-12)
        controls=np.concatenate([np.broadcast_to(np.eye(17),(len(s),17,17)),W,mark],axis=2)
        yield h,tags,mass,controls,tail,int((overlap>1.e-12).sum())


def basis(X):
    q,d,_=np.linalg.svd(X,full_matrices=False)
    return q[:,d>d[0]*1.e-9]


def geometry(controls,mass):
    X=np.column_stack([controls.reshape(-1,39),mass.reshape(-1,3)])
    rank=basis(X).shape[1]
    for j in range(39,42):
        q=basis(np.delete(X,j,axis=1))
        a=X[:,j]
        weights=np.einsum('ij,i->j',q,a,optimize=False)
        err=a-np.einsum('ij,j->i',q,weights,optimize=False)
        assert np.isfinite(err).all()
        yield rank,q.shape[1],0. if rank==q.shape[1] else np.sqrt(np.mean(err**2))
