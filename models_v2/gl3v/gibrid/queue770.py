"""K773. Replay levels, donor shrinkage and redistribution under a fixed sum."""
import numpy as np
from . import queue769 as prior
from .queue746 import trainmask

KEYS='LHR'


def variants(k):
    return 'UPFM'+('W' if k=='H' else '')


def sample(names,s,y,v,z,x,xp,cut):
    data=prior.sample(names,s,y,v,z,x,cut)
    ok=trainmask(names,y,v)
    if not (np.isfinite(xp)&(xp>0)).all():
        raise ValueError('old XP')
    j,i=np.where(ok)
    r=np.divide(y,xp,out=np.zeros_like(xp),where=ok)
    cohort=(v[:,:,None]==v[:,None,:])&ok[:,None,:]&~np.eye(17,dtype=bool)
    total=(cohort*r[:,None,:]).sum(2)[j,i]
    q=total/data[4].clip(min=1)
    if not np.isfinite(r).all() or not (q[data[4]>=9]>0).all():
        raise ValueError('relative risk')
    return data+(r[ok],q)


def relative(xp,on,e):
    if not (np.isfinite(xp)&(xp>0)).all() or not np.isfinite(e).all():
        raise ValueError('inputs')
    total=(xp*on).sum(1)
    mean=(e*on*xp).sum(1)/np.where(total>0,total,1.)
    d=np.where(on&(on.sum(1)>1)[:,None],e-mean[:,None],0.)
    limit=np.maximum(1.,2*np.abs(d).max(1))
    g=xp*(1+d/limit[:,None])
    assert np.allclose(g.sum(1),xp.sum(1),rtol=1.e-11,atol=0.)
    return g,int((limit>1.).sum())


def apply(past,feat,xp):
    on=np.zeros_like(xp,dtype=bool)
    ans={k+'_'+v:xp.copy() for k in KEYS for v in variants(k)}
    raw={v:np.zeros_like(xp) for v in variants('R')}
    for j,item in enumerate(past):
        x=item[3]
        keep=(x[:,0]>0)&(item[4]>=9)
        live=feat[:,j,0]>0
        if keep.sum()<2 or not live.any():
            continue
        on[:,j]=live
        u=x[keep]
        current=feat[live,j]
        w,_,_=prior.neighbours(u,current)
        mirror=current.copy()
        mirror[:,-1]*=-1
        m=prior.neighbours(u,mirror)[0][1]
        weights=[np.full_like(m,1./len(u)),*w,m]
        a0=mu=None
        for label,vec in zip('UPFM',weights):
            a=(vec*item[7][keep]).sum(1)
            b=(vec*item[8][keep]).sum(1)
            lam=1./(1.+22.*(vec*vec).sum(1))
            level=xp[live,j]
            ans['L_'+label][live,j]=level*a
            ans['H_'+label][live,j]=level*(lam*a+(1.-lam)*b)
            raw[label][live,j]=a-b
            if label=='P':
                a0,mu=a,b
            if label=='F':
                ans['H_W'][live,j]=level*(lam*a0+(1.-lam)*mu)
    limits=dict(L=0,H=0)
    for label,e in raw.items():
        ans['R_'+label],n=relative(xp,on,e)
        if label=='F':
            limits['R']=n
    for g in ans.values():
        if not (np.isfinite(g)&(g>0)).all() or not np.array_equal(xp[~on],g[~on]):
            raise ValueError('issued')
    return ans,on,limits


def effects(y,v,on,limited,gp,gf):
    mask=y>0
    q=np.broadcast_to(1./(17*mask.sum(0)),mask.shape)[mask]
    k=gp[mask]/gf[mask]-1.
    linear=q*(1-y[mask]/gp[mask])*k
    price=q*(k-np.log1p(k))
    gain=linear-price
    dates,index=np.unique(v[mask],return_inverse=True)
    bydate=np.bincount(index,weights=gain)
    return dict(actions=on.sum(),assessed=(on&mask).sum(),limited=limited,
                dates=len(dates),wins=(bydate>1.e-12).sum(),top=bydate.max(),bottom=bydate.min(),
                remain_min=gain.sum()-bydate.max(),remain_max=gain.sum()-bydate.min(),
                shift=(q*np.abs(gf[mask]/gp[mask]-1.)).sum(),negative=gain.clip(max=0.).sum(),
                linear=linear.sum(),price=price.sum(),gain=gain.sum())
