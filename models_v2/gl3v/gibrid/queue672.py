"""K675. Conditional first moments on individual trading clocks."""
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


RATES=2.**(-1./np.array([1.,5.,22.]))


def profile(u,v,w,prior):
    num=(w[:,None]*(v[:,None]-u[:,None]*RATES)).sum(axis=0)
    return np.maximum(0.,(num+22.*prior)/(w.sum()+22.))


def measure(u,v,a,prior):
    z=v[:,None]/(a+u[:,None]*RATES)
    loss=np.mean(z-1.-np.log(z),axis=0)
    wt=prior*np.exp(-22.*(loss-loss.min()))
    nu=wt/wt.sum()
    if not (np.isfinite(nu)&(nu>0.)).all() or abs(nu.sum()-1.)>1.e-12:
        raise ArithmeticError('rate mass')
    return loss,nu


def fit_one(x,y,a,j):
    cells=np.bincount(2*a+j,minlength=4)
    row=dict(zip(('n00','n01','n10','n11'),cells))
    if not cells.min():
        return row
    mat=cells.reshape(2,2)
    P=(mat+1.)/(mat.sum(axis=1,keepdims=True)+2.)
    np.testing.assert_allclose(P.sum(axis=1),1.,rtol=0.,atol=1.e-12)
    L=y.mean()
    u,v=x/L,y/L
    if np.ptp(u)<=1.e-12:
        return row
    w=1./(1.+u)**2
    offsets=profile(u,v,w,1.-RATES)
    loss,nu=measure(u,v,offsets,np.ones(3))
    rho=nu@RATES
    ell=L*(nu@offsets)/(1.-rho)
    variance=nu@((RATES-rho)**2)
    row.update(n=len(x),W=w.sum(),L=L,spread=np.ptp(u),shrink=22./(22.+w.sum()),
               tv=.5*abs(nu-1./3.).sum(),variance=variance,ell=ell,rho=rho,bound=int(rho in (0.,1.)))
    for i in range(2):
        take=j==i
        offset=profile(u[take],v[take],w[take],offsets)
        d,m=measure(u[take],v[take],offsets,nu)
        rate=m@RATES
        row['rho'+str(i)]=rate
        row['bound'+str(i)]=int(rate in (0.,1.))
        row['ell'+str(i)]=L*(nu@offset)/(1.-rho)
        row['gap'+str(i)]=(1.-P[i,i])*variance
        for k in range(2):
            row['P'+str(i)+str(k)]=P[i,k]
        for k in range(3):
            row[f'a{i}_{k}']=offset[k]
            row[f'd{i}_{k}']=d[k]
            row[f'nu{i}_{k}']=m[k]
    for k in range(3):
        row[f'a_{k}']=offsets[k]
        row[f'd_{k}']=loss[k]
        row[f'nu_{k}']=nu[k]
    if min(row['ell'],row['ell0'],row['ell1'])<=0. or not np.isfinite(list(row.values())).all():
        raise ArithmeticError('level')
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


def renewal(P,nu,h):
    z=np.eye(2)[:,:,None]*nu
    for _ in range(h):
        active=z*RATES
        z=active*np.diag(P)[None,:,None]+(active[:,::-1,:].sum(axis=2)*np.array([P[1,0],P[0,1]]))[:,:,None]*nu
    return z.sum(axis=(1,2))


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
    nu=np.array([r[f'nu_{k}'] for k in range(3)])
    other=np.array([[b['P00'],b['P01']],[b['P10'],b['P11']]])
    a=np.column_stack([renewal(P,nu,h),np.full(2,nu@(RATES**h)),renewal(other,nu,h)])-rho**h
    return z,v,a


def channels(x,n,j,r,peer,H):
    ell=r['ell']
    u=x-ell
    base=ell+r['rho']**H*u
    v=np.zeros((len(x),3,6))
    v[:,:,1:4]=np.log1p((np.column_stack([base,x,np.full_like(x,ell)])-n[:,None])/n[:,None])[:,None]
    S,V,A=effects(r,peer,H)
    for k,diff in enumerate((S[j],V[j]*u[:,None],A[j]*u[:,None])):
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
    if 'rho' not in rows[0]:
        m=0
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
