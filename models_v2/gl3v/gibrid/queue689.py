"""K692. Estimate in subspaces of the 17 by 3 log adjustment."""
import numpy as np
from . import queue688 as base
from .queue688 import CHANNELS,LIMIT,PARENTS,prev,records,split,neighbors,solve

MODELS=tuple(k+t for k in CHANNELS for t in 'RLEGDC')+('U','K','J')


def projectors():
    names=np.eye(17)-np.ones((17,17))/17.
    terms=np.eye(3)-np.ones((3,3))/3.
    maps={'S':np.kron(names,np.eye(3)),'V':np.kron(np.eye(17),terms),
          'A':np.kron(names,terms),'K':np.eye(51)-np.ones((51,51))/51.}
    for key,rank in zip('SVAK',[48,34,32,50]):
        a=maps[key]
        np.testing.assert_array_equal(a,a.T)
        np.testing.assert_allclose(a.sum(1),0.,atol=1.e-12)
        np.testing.assert_allclose(np.einsum('ij,jk->ik',a,a),a,atol=1.e-12)
        assert np.linalg.matrix_rank(a)==rank
    maps['J']=maps['A']
    return maps


def controls(k):
    return [k+t for t in 'LEGDC']+['U','K','J']


def projection_stats(w,r):
    r=r.reshape(-1,51)
    w=w.reshape(-1,51,4)
    if not np.isfinite(r).all() or not np.isfinite(w).all() or (r<0).any():
        raise ValueError('input')
    raw=w.reshape(-1,204)
    pairs=(raw[:,:,None]*raw[:,None,:]).reshape(len(r),-1)
    # First coordinate is the constant; the other 51 are realized ratios.
    aug=np.column_stack([np.ones(len(r)),r])
    tensor=np.einsum('si,sj->ij',aug,pairs,optimize=False)
    return w,r,tensor.reshape(52,51,4,51,4)


def projected(stats,P,W):
    w,r,sums=stats
    linear=r-1.
    # Per-observation Hessian is affine in r.
    H=np.zeros((52,51,51))
    i=np.arange(51)
    H[0]=np.eye(51)
    H[i+1,i,i]=1.
    if W is not None:
        linear=linear+r-np.einsum('si,ij->sj',r,W)
        H[i+1,i,i]+=1.
        H[1:,i,i]+=W
        H[i+1,i,:]-=W
        H[i+1,:,i]-=W
    middle=np.einsum('ij,djk->dik',P,H)
    weights=np.einsum('dik,kj->dij',middle,P)
    M=np.einsum('dij,diajb->iajb',weights,sums).reshape(204,204)/68.
    right=np.einsum('si,ij->sj',linear,P)
    q=np.einsum('si,sij->ij',right,w).reshape(204)/34.
    np.testing.assert_allclose(M,M.T,atol=1.e-9,rtol=1.e-9)
    return (M+M.T)*.5,q


def actions(w,fits):
    maps=projectors()
    out={}
    for rule in MODELS:
        b=(w*fits[rule][0]).sum(-1)
        if rule=='U' or rule.endswith('C'):
            out[rule]=(np.clip(b,-LIMIT,LIMIT),abs(b)>LIMIT)
            continue
        p=maps[rule[0]]
        d=np.einsum('ij,sj->si',p,b.reshape(-1,51),optimize=False)
        peak=abs(d).max(1,keepdims=True)
        adj=d*(LIMIT/np.maximum(LIMIT,peak))
        for a in [d,adj]:
            np.testing.assert_allclose(a,np.einsum('ij,sj->si',p,a),atol=1.e-9,rtol=0.)
        out[rule]=(adj.reshape(b.shape),np.broadcast_to(peak>LIMIT,d.shape).reshape(b.shape))
    return out


def fit(w,r):
    if not len(w):
        return {k:(np.zeros((17,3,4)),np.zeros((3,4)),0.) for k in MODELS}
    stats=projection_stats(w,r)
    graphs=neighbors()
    maps=projectors()
    fits={}
    old=base.fit(w,r)
    for k in 'SVAKJ':
        M,q=projected(stats,maps[k],graphs[k])
        if k in 'KJ':
            fits[k]=solve(M,q,'R')
            continue
        for mode in 'RGD':
            fits[k+mode]=solve(M,q,mode)
        fits[k+'L']=solve(*projected(stats,maps[k],None),'R')
        fits[k+'C']=fits[k+'E']=old[k+'R']
    fits['U']=old['U']
    return fits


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
