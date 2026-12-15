"""K698. Linearized profile with predictable precision."""
import numpy as np
from . import queue693 as base
from .queue693 import CHANNELS, PARENTS, LIMIT, records, split, prev, MODELS, controls
from .queue693 import N, CENTER as P

OLD={'U':'VL','K':'VR','J':'U'}
MATCH={'VE':'SR','AE':'VR'}
I=np.eye(N)


def operators(c):
    if c.shape[1:]!=(N,N) or not np.isfinite(c).all():
        raise ValueError('covariance')
    q=16./np.einsum('tij,ji->t',c,P)
    out={'S':q[:,None,None]*P}
    for kind,h in [('V',c*I),('A',c)]:
        inv=np.linalg.solve(h,np.broadcast_to(I,h.shape))
        z=inv.sum(axis=2)
        mat=inv-z[:,:,None]*z[:,None,:]/z.sum(1)[:,None,None]
        np.testing.assert_allclose(np.einsum('tij,tjk,kl->til',mat,h,P),np.broadcast_to(P,c.shape),atol=1.e-9,rtol=1.e-9)
        out[kind]=mat*(16.*q/np.trace(mat,axis1=1,axis2=2))[:,None,None]
    for mat in out.values():
        np.testing.assert_allclose(mat,mat.swapaxes(1,2),atol=1.e-9,rtol=1.e-9)
        np.testing.assert_allclose(mat.sum(2),0.,atol=1.e-9)
        np.testing.assert_allclose(np.trace(mat,axis1=1,axis2=2),16.*q,rtol=1.e-9,atol=1.e-9)
    return q,out


def past(t,v,r):
    n=len(t)
    if (t[1:]<=t[:-1]).any() or np.isnat(v).any() or (v<=t[:,None,None]).any():
        raise ValueError('dates')
    if r.shape!=v.shape or (r<0.).any() or not np.isfinite(r).all():
        raise ValueError('ratios')
    maturity=v.max((1,2))
    if (maturity[1:]<=maturity[:-1]).any():
        raise ValueError('maturity')
    end=np.searchsorted(maturity,t,side='left')
    start=np.maximum(0,end-22)
    days=end-start
    a=r.mean(1)
    e=r-a[:,None,:]
    stats=[]
    frames=[]
    for j in range(3):
        mass=np.ones(n)
        c=np.empty((n,N,N))
        for i,(l,u) in enumerate(zip(start,end)):
            x=e[l:u,:,j]
            c[i]=(22.*I+np.einsum('si,sj->ij',x,x))/(22+u-l)
            mass[i]=(22.+a[l:u,j].sum())/(22+u-l)
        q,mats=operators(c)
        frames.append((mass,mats))
        stats.append((q,abs(mats['V']-mats['S']).max((1,2)),abs(mats['A']-mats['V']).max((1,2))))
    rows=[]
    for i,k in enumerate(days):
        lo,hi=start[i],end[i]-1
        for j,h in enumerate(prev.H):
            q,vs,av=stats[j]
            rows.append(dict(t=str(t[i]),h=h,k=k,first=str(t[lo]) if k else '',
                last=str(t[hi]) if k else '',mature=str(maturity[hi]) if k else '',
                M=frames[j][0][i],q=q[i],VS=vs[i],AV=av[i]))
    return frames,rows


def solve(w,r,rule,frame):
    if rule in OLD:
        return base.solve(w,r,OLD[rule])
    m,ops=frame
    key,mode=rule
    if mode=='L':
        m=np.ones_like(m)
    if mode=='E':
        key={'S':'I','V':'S','A':'V'}[key]
    q=P if key=='I' else ops[key]
    d,reg=base.incidence(w,mode)
    d=d*m[:,None,None]
    wd=np.einsum('tij,tjk->tik',np.broadcast_to(q,(len(r),N,N)),d)
    e=r-r.mean(1,keepdims=True)
    rhs=np.einsum('tij,ti->j',wd,e)/N
    mat=reg+np.einsum('tij,tik->jk',d,wd)/N
    mat=.5*(mat+mat.T)
    b=np.linalg.solve(mat,rhs)
    err=abs(np.einsum('ij,j->i',mat,b)-rhs).max()/(1.+abs(rhs).max())
    if not err<=1.e-10:
        raise ArithmeticError('normal equations')
    b=b.reshape(-1,4)
    if mode=='G':
        return np.tile(b,(N,1)),b[0],err
    theta=b.sum(0)/18. if mode!='D' else np.zeros(4)
    return b,theta,err


def prepare(w,rule):
    return base.prepare(w,'R' if rule.endswith('E') else rule)


def fit(w,r,t,v):
    if not len(w):
        return base.fit(w,r),[]
    frames,rows=past(t,v,r)
    if not any(row['k'] for row in rows):
        raise ValueError('no matured feedback')
    out={}
    for rule in MODELS:
        a=prepare(w,rule)
        b,c,e=zip(*(solve(a[:,:,h],r[:,:,h],rule,frames[h]) for h in range(3)))
        out[rule]=(np.stack(b,axis=1),np.stack(c),max(e))
    for k,j in MATCH.items():
        np.testing.assert_array_equal(out[k][0],out[j][0])
    return out,rows


def actions(w,fits):
    out={}
    for rule in MODELS:
        b=(prepare(w,rule)*fits[rule][0]).sum(-1)
        b-=b.mean(axis=1,keepdims=True)
        peak=abs(b).max(axis=(1,2),keepdims=True)
        scaled=b*(LIMIT/np.maximum(LIMIT,peak))
        for x in (b,scaled):
            np.testing.assert_allclose(x.sum(1),0.,atol=1.e-9)
        out[rule]=(scaled,np.broadcast_to(peak>LIMIT,b.shape))
    return out


def check_distances(key,w,fits,out):
    if not len(w):
        return
    a=actions(w,fits)
    for k in CHANNELS:
        for j in controls(k):
            dist=abs(a[k+'R'][0]-a[j][0]).max()
            if min(abs(fits[k+'R'][0]-fits[j][0]).max(),dist)<=1.e-12:
                raise ValueError('indistinguishable')
            out['distance'].append(dict(**key,channel=k,control=j,maximum=dist))


def forecast(xp,t,fits):
    w=prev.features(xp,t)
    out={}
    for key,(a,cap) in actions(w,fits).items():
        result=xp*np.exp(a)
        if (result<=0).any() or not np.isfinite(result).all():
            raise ArithmeticError('price')
        out[key]=(result,cap)
    return out
