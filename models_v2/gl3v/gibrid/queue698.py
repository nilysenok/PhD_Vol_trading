"""K701. Transfer the profile slope without the fitted margins."""
import numpy as np
from . import queue693 as base
from .queue693 import CHANNELS, PARENTS, LIMIT, records, split, prev, MODELS, controls, N

OLD={'U':'VR','K':'U'}
I=np.eye(N)


def pieces(r,z):
    if (r<0).any() or not np.isfinite([r,z]).all() or len(r)<1:
        raise ValueError('input')
    design=z[:,:,None]*I
    m,a,mu=r.mean(0),r.mean(1),r.mean()
    d=z-z.mean(0)
    out={}
    out['J']=(((r-1)*z).sum(0)/N,np.diag((z*z).sum(0))/N)
    out['S']=(((r-m)*z).sum(0)/N,np.diag(m*(d*d).sum(0))/N)
    if mu>0:
        f=a[:,None]*m/mu
        x=design-np.einsum('t,tij->ij',a,design)/a.sum()
        x=x-(np.einsum('i,tij->tj',m,x)/m.sum())[:,None,:]
        fx=x*f[:,:,None]
        for j in (0,1):
            np.testing.assert_allclose(fx.sum(j),0.,atol=1.e-9)
        out['V']=(((r-f)*z).sum(0)/N,np.einsum('tij,tik->jk',x,fx)/N)
    else:
        out['V']=(np.zeros(N),np.zeros((N,N)))
    dz=np.diff(z,axis=0)
    out['A']=((np.diff(r,axis=0)*dz).sum(0)/(4*N),
        np.diag(((r[1:]+r[:-1])*dz**2).sum(0))/(8*N))
    return out


def moments(r,z,s):
    iq=s.astype('datetime64[M]').astype(int)//3
    if (s[1:]<=s[:-1]).any():
        raise ValueError('order')
    agg={k:(np.zeros(N),np.zeros((N,N))) for k in 'SVAJ'}
    for t in np.unique(iq):
        y,u=r[iq==t],z[iq==t]
        x=pieces(y,u)
        mu=y.mean()
        mean=y.mean(0)
        effect=((y.mean(1,keepdims=True)-mu)*u).sum(0)/N
        np.testing.assert_allclose(effect.sum(),0.,atol=1.e-9)
        np.testing.assert_allclose(x['S'][0]+(mean-1)*u.sum(0)/N,x['J'][0],atol=1.e-9,rtol=0.)
        scale=mean/mu if mu>0 else np.ones(N)
        np.testing.assert_allclose(x['S'][0]-x['V'][0],effect*scale,atol=1.e-9,rtol=0.)
        for k,(g,h) in x.items():
            np.testing.assert_allclose(h.T,h,atol=1.e-10,rtol=0.)
            if np.linalg.eigvalsh(h).min() < -1.e-10:
                raise ArithmeticError('curvature')
            agg[k]=(agg[k][0]+g,agg[k][1]+h)
    return agg


def solve(g,h,mode):
    if mode in 'GD':
        mat=.5*(h+h.T)+22.*(I-(1./18. if mode=='G' else 0.))
        b=np.linalg.solve(mat,g)
        err=abs(np.einsum('ij,j->i',mat,b)-g).max()/(1.+abs(g).max())
        theta=b.sum()/18. if mode=='G' else 0.
    else:
        theta=g.sum()/(22.+h.sum())
        b=np.full(N,theta)
        err=abs((22.+h.sum())*theta-g.sum())/(1.+abs(g.sum()))
    if not err<=1.e-10:
        raise ArithmeticError('solve')
    return b,theta,err


def signal(w,k):
    if k.endswith('C'):
        u=w[:,:,:,3]
        return u-u.mean(1,keepdims=True)
    return w[:,:,:,2]


def fit(w,r,s,key,names,out):
    allmom={}
    for suffix in ('','C'):
        x=signal(w,suffix)
        for j,h in enumerate(prev.H):
            for k,(g,m) in moments(r[:,:,j],x[:,:,j],s).items():
                if suffix and k=='J':
                    continue
                tag=k+suffix
                allmom[tag,j]=g,m
                for i,name in enumerate(names):
                    row={'h'+str(l):v for l,v in enumerate(m[i])}
                    out['moments'].append(dict(**key,channel=tag,h=h,ticker=name,g=g[i],**row))
    if not len(w):
        return base.fit(w,r)
    result={}
    for k in MODELS:
        if k in OLD:
            a=base.prepare(w,OLD[k])
            b,c,e=zip(*(base.solve(a[:,:,h],r[:,:,h],OLD[k]) for h in range(3)))
            result[k]=(np.stack(b,axis=1),np.stack(c),max(e))
            continue
        x=signal(w,k)
        b=np.zeros((N,3,4))
        c=np.zeros((3,4))
        err=0.
        for j in range(3):
            b[:,j,0],c[j,0],v=solve(*allmom[k if k.endswith('C') else k[0],j],k[-1])
            err=max(err,v)
        if not k.endswith('L'):
            b[:,:,1]=(x[-22:] if k.endswith('E') else x).mean(0)
        result[k]=b,c,err
    return result


def actions(w,fits):
    out={}
    for rule in MODELS:
        beta=fits[rule][0]
        if rule in OLD:
            b=(base.prepare(w,OLD[rule])*beta).sum(-1)
        else:
            b=(signal(w,rule)-beta[:,:,1])*beta[:,:,0]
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
            gap=abs(fits[k+'R'][0][:,:,0]-fits[j][0][:,:,0]).max()
            if dist<=1.e-12 or (j[-1] in 'GDCJ' and gap<=1.e-12):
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
