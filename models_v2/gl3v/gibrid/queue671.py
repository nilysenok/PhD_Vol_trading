"""K674. Conditional first moments on individual trading clocks."""
from functools import lru_cache
import numpy as np
from .screen591 import source
from .queue664 import indicators
from .queue660 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    BREAK,split,ready,sample,merged,prepare,apply,contrast,cosine,pack19)


def states(panel,axis,names):
    I=indicators(panel,axis,names)
    k=(I==1).sum(axis=1,keepdims=True)-(I==1)
    u=(I<0).sum(axis=1,keepdims=True)-(I<0)
    J=np.where(k>=8,1,np.where(k+u<8,0,-1))
    X=np.full(I.shape,-1.,float)
    N=X.copy()
    has=np.zeros(I.shape,bool)
    for i,ticker in enumerate(names):
        rows=panel.loc[panel.ticker==ticker]
        t=axis.searchsorted(rows.date.to_numpy('datetime64[D]'))
        has[t,i]=True
        q=np.rint(rows.rv.to_numpy(float)*1.e12).astype(np.int64)
        X[t,i]=q
        if len(t)>22:
            N[t[22:],i]=np.lib.stride_tricks.sliding_window_view(q,23)[:,:22].sum(axis=1)/22.
    N[I<0]=-1.
    ok=(I>=0)&(J>=0)&(X>0.)
    if np.any(ok&(N<=0)):
        raise ValueError('invalid reference')
    return X,N,I,J,has,ok


def fit_one(x,y,a,j):
    cells=np.bincount(2*a+j,minlength=4)
    row=dict(zip(('n00','n01','n10','n11'),cells))
    if not cells.min():
        return row
    mat=cells.reshape(2,2)
    P=(mat+1.)/(mat.sum(axis=1,keepdims=True)+2.)
    np.testing.assert_allclose(P.sum(axis=1),1.,rtol=0.,atol=1.e-12)
    ell=y.mean()
    w=((x-ell)/(x+ell))**2
    v=(x-ell)*(y-ell)/(x+ell)**2
    rho=float(np.clip((1.+v.sum())/(2.+w.sum()),0.,1.))
    row.update(n=len(x),W=w.sum(),kappa=2.+w.sum(),ell=ell,rho=rho,bound=int(rho in (0.,1.)))
    for i in range(2):
        take=j==i
        r=float(np.clip((22.*rho+v[take].sum())/(22.+w[take].sum()),0.,1.))
        row['rho'+str(i)]=r
        row['bound'+str(i)]=int(r in (0.,1.))
        row['ell'+str(i)]=(y[take].sum()+22.*ell)/(take.sum()+22.)
        for k in range(2):
            row['P'+str(i)+str(k)]=P[i,k]
    return row


def fit(arrays,stop):
    X,N,I,J,has,ok=arrays
    rows=[]
    for i in range(X.shape[1]):
        t=np.flatnonzero(has[:stop,i])
        both=ok[t[:-1],i]&ok[t[1:],i]
        a,b=t[:-1][both],t[1:][both]
        rows.append(fit_one(X[a,i],X[b,i],J[a,i],J[b,i]))
    if not all('rho' in r for r in rows):
        rows=[{k:v for k,v in row.items() if k.startswith('n') and len(k)==3} for row in rows]
    return rows


def moment(kappa,rho,H):
    if rho in (0.,1.):
        return rho
    j=np.arange(H)
    return np.prod((kappa*rho+j)/(kappa+j))


def effects(r,b,h):
    ell,rho=r['ell'],r['rho']
    P=np.array([[r['P00'],r['P01']],[r['P10'],r['P11']]])
    step=np.eye(2)
    fixed=np.eye(2)
    peer=np.eye(2)
    dr=np.array([r['rho0'],r['rho1']])
    dc=np.array([b['rho0'],b['rho1']])
    l=np.array([r['ell0'],r['ell1']])-ell
    c=np.array([b['ell0'],b['ell1']])*ell/b['ell']-ell
    z=np.zeros((2,3))
    for j in range(h):
        step=step@P
        z=rho*z+(1.-rho)*np.column_stack([step@l,l,step@c])
        fixed=(fixed@P)*dr
        peer=(peer@P)*dc
    v=np.column_stack([fixed.sum(axis=1),dr**h,peer.sum(axis=1)])-rho**h
    a=np.array([moment(r['kappa'],rho,h),
                moment(r['kappa'],rho,h//2)*moment(r['kappa'],rho,h-h//2),
                moment(b['kappa'],rho,h)])-rho**h
    return z,v,a


def channels(x,n,j,r,peer,H):
    ell=r['ell']
    u=x-ell
    base=ell+r['rho']**H*u
    v=np.zeros((len(x),3,6))
    v[:,:,1:4]=np.log1p((np.column_stack([base,x,np.full_like(x,ell)])-n[:,None])/n[:,None])[:,None]
    S,V,A=effects(r,peer,H)
    for k,diff in enumerate((S[j],V[j]*u[:,None],A*u[:,None])):
        if np.any(base[:,None]+diff<=0.):
            raise ArithmeticError('nonpositive moment')
        v[:,k][:,[0,4,5]]=np.log1p(diff/base[:,None])
    if not np.isfinite(v).all():
        raise ValueError('nonfinite')
    return v


class History:
    def __init__(self,panel,axis,names):
        self.names=names
        self.arrays=states(panel,axis,names)
        self.fits={}
        months=axis.astype('datetime64[M]').astype(int)
        for q in np.unique(months[axis>=np.datetime64('2015-01-01')]//3):
            idx=np.flatnonzero(months//3==q)
            for stop in (idx[0],idx[-1]):
                clipped=panel.loc[panel.date<axis[stop]].copy()
                prefix=states(clipped,axis[:stop],names)
                for x,y in zip(prefix,self.arrays):
                    np.testing.assert_array_equal(x,y[:stop])
                params=fit(prefix,stop)
                if params!=fit(self.arrays,stop):
                    raise ValueError('future')
                if stop==idx[0]:
                    self.fits[stop]=params


@lru_cache(maxsize=2)
def panel_data(end):
    panel=source(end)
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    return panel,axis,History(panel,axis,sorted(panel.ticker.unique()))


def extract(axis,raw,names,days,cut,h):
    ix=axis.searchsorted(days)-1
    if (ix<0).any() or (axis[ix]>=days).any() or days[0]<cut or names!=raw.names:
        raise ValueError('history')
    rows=raw.fits[axis.searchsorted(cut)]
    X,N,I,J,has,ok=(a[ix] for a in raw.arrays)
    m=min(r[k] for r in rows for k in ('n00','n01','n10','n11'))
    ready_now=ok&(m>0)
    out=np.zeros((*ok.shape,62))
    if m>0:
        for i,r in enumerate(rows):
            use=ready_now[:,i]
            z=channels(X[use,i],N[use,i],J[use,i],r,rows[(i+1)%17],h+1)
            for j in range(3):
                pos=26+12*j
                out[use,i,pos:pos+6]=z[:,j]
                out[use,i,pos+6:pos+12]=1.
    return out,axis[ix],(axis[ix],X,N,I,J,ready_now),int(m)


def describe(tag,block,names,days,axis,net):
    for s,d,X,N,I,J,ok in zip(days,*net):
        for i,name in enumerate(names):
            yield dict(branch=tag,block=block,s=str(s),d=str(d),ticker=name,
                       Q=X[i],N=N[i],I=I[i],J=J[i],ready=int(ok[i]))
