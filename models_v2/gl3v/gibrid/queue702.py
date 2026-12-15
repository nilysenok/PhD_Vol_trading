"""K705. Equal-degree rotations and three differential contrasts."""
import io
from functools import lru_cache
from hashlib import sha256
import numpy as np
import pandas as pd
from .queue701 import prior,moments,ROOT,N,I,P,mv,lap,CHANNELS,prev

FILES=dict(networks='7866612549c427c3c6dd41384eb0588ddef2a22b39c9f7f4600d9f4437a07737',
           coeff='7e78b69bea3a91a062371119e83fa22f9b70e27d38dd732ff62ed7e18f1c638c')


@lru_cache(None)
def archive(name):
    raw=(ROOT/'early_701'/(name+'.csv')).read_bytes()
    if sha256(raw).hexdigest()!=FILES[name]:
        raise ValueError(name)
    return pd.read_csv(io.BytesIO(raw),dtype={'block':str},float_precision='round_trip')


def normalize(w):
    if (w.shape!=(N,N) or w.diagonal().any() or not ((w+I)>0.).all()
            or not np.array_equal(w,w.T)):
        raise ValueError('input')
    v=np.zeros(N)
    for _ in range(60):
        z=w*np.exp(v[:,None]+v[None,:])
        d=z.sum(1)
        if abs(d-1.).max()<=1.e-13:
            error=np.log((z+I)/(w+I))-v[:,None]-v[None,:]
            if abs(error*(1.-I)).max()>1.e-11:
                raise ArithmeticError('potentials')
            return z
        v+=np.linalg.solve(z+np.diag(d),1.-d)
    raise ArithmeticError('degrees')


def graph(key,names,out):
    a=archive('networks')
    u=a[(a.branch==key['branch'])&(a.block==key['block'])&(a.rule=='AR')]
    i,j=np.triu_indices(N,1)
    if list(u.i)!=list(np.array(names)[i]) or list(u.j)!=list(np.array(names)[j]):
        raise ValueError('graph layout')
    w=np.zeros((N,N))
    w[i,j]=w[j,i]=u.w.to_numpy()
    z=normalize(w)
    for l,m in zip(i,j):
        out['networks'].append(dict(**key,i=names[l],j=names[m],w=z[l,m]))
    return z


def solve(g,h,z):
    b=g.sum()/(22.+h.sum())
    q=mv(P,g-b*h.sum(1))
    M=np.einsum('ij,jk,kl->il',P,h,P)+22.*I
    E=lap((1.-I)/(N-1))
    e=np.linalg.solve(M+22.*E,q)
    e2=e.dot(mv(M,e))
    if e2<=1.e-24:
        raise ValueError('zero e')
    maps=np.stack([lap(np.roll(z,(k,k),(0,1))) for k in range(N)])
    eig=np.linalg.eigvalsh(maps)
    if abs(eig-eig[:1]).max()>1.e-10:
        raise ArithmeticError('spectrum')
    normal=M+22.*maps
    d=np.linalg.solve(normal,np.broadcast_to(q,(N,N))[...,None])[...,0]
    md=np.einsum('ij,kj->ki',M,d)
    d2=(d*md).sum(1)
    if not (d2>1.e-24).all():
        raise ValueError('zero d')
    if abs(np.einsum('kij,kj->ki',normal,d)-q).max()>1.e-10*(1.+abs(g).max()):
        raise ArithmeticError('gradient')
    S=d-e
    V=d*np.sqrt(e2/d2)[:,None]-e
    A=d-e*(mv(md,e)/e2)[:,None]
    np.testing.assert_allclose(np.einsum('kij,kj->ki',normal,S),
                               22.*np.einsum('kij,j->ki',E-maps,e),atol=1.e-10)
    np.testing.assert_allclose(np.einsum('ki,ij,kj->k',V+e,M,V+e),e2,atol=1.e-10)
    np.testing.assert_allclose(mv(A,mv(M,e)),0.,atol=1.e-10)
    arr=np.stack([S,V,A])
    np.testing.assert_allclose(arr.sum(-1),0.,atol=1.e-10)
    norms=np.sqrt(np.einsum('cki,ij,ckj->ck',arr,M,arr))
    return arr,norms,e+b


def design(z,arr):
    x=z[:,None,:]*arr[None,:,:]
    return x-x.mean(2,keepdims=True)


def support(z,arr):
    x=design(z,arr)
    a=abs(x[:,0]).max()
    diff=abs(x[:,0]-x[:,1:].mean(1)).max()
    if not min(a,diff)>1.e-12:
        raise ValueError('indistinguishable')
    return dict(maximum=a,difference=diff)


def check(key,h,names,center,b,g,H):
    a=prior.subset('moments',key)
    u=a[(a.channel=='S')&(a.h==h)]
    c=archive('coeff')
    e=c[(c.branch==key['branch'])&(c.block==key['block'])&(c.h==h)&(c.rule=='AE')]
    if list(u.ticker)!=names or list(e.ticker)!=names:
        raise ValueError('layout')
    np.testing.assert_allclose(u[['g']+['h'+str(i) for i in range(N)]].values,
                               np.column_stack([g,H]),rtol=1.e-9,atol=1.e-9)
    np.testing.assert_allclose(e[['b0','bx']].values,np.column_stack([b,center]),
                               rtol=1.e-9,atol=1.e-9)


def measure(z,r,arr):
    l=design(z,arr)
    w=((r[:,None,:]-1.)*l).mean(2)
    H=(r[:,None,:]*l**2).mean((0,2))
    W=w.mean(0)
    delta=w[:,0]-w[:,1:].mean(1)
    minimum=((delta.sum()-delta)/(len(delta)-1)).min()
    if not np.isfinite([W,H]).all():
        raise ArithmeticError('moments')
    return W,H,dict(own=W[0],other=W[1:].mean(),minimum=minimum,
                    wins=(W[0]-W[1:]>1.e-10).sum(),good=W[0]>1.e-10 and minimum>1.e-10)
