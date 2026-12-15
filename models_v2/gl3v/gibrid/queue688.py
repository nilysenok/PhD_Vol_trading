"""K691. Simultaneous quadratic score for 51 tasks."""
import numpy as np
from . import queue687 as prev
from .queue645 import split

CHANNELS='SVA'
MODELS=tuple(k+t for k in CHANNELS for t in 'RLEGD')+('U','C','K','J')
PARENTS=prev.cache621.PARENTS
LIMIT=np.log(2.)


def neighbors():
    maps={k:np.eye(51)-v for k,v in prev.operators().items()}
    maps['J']=(maps['S']+maps['V'])/2.
    return maps


def controls(k):
    return [k+t for t in 'LEGD']+['U','C','K','J']


def moments(w,r):
    r=r.reshape(-1,51)
    w=w.reshape(-1,51,4)
    if not len(w) or not np.isfinite(w).all() or not np.isfinite(r).all() or (r<0).any():
        raise ValueError('input')
    a=w.reshape(len(w),204)
    total=np.einsum('si,sj->ij',a,a,optimize=False)
    prod=np.einsum('si,sj->ij',(w*r[:,:,None]).reshape(a.shape),a,optimize=False)
    return w,r,total,(prod+prod.T)*.5


def system(stats,graph,mode):
    w,r,unit,both=stats
    linear=(r-1.)/2.
    diag=(r+1.)/4.
    mat=np.zeros((204,204))
    if mode=='C':
        linear=r-1.
        diag=r
    if graph is not None:
        other=np.einsum('si,ij->sj',r,graph,optimize=False)
        if mode!='E':
            linear=linear+(r-other)/2.
        if mode!='L':
            diag=diag+(r+other)/4.
            cross=both
        else:
            diag=diag+.5
            cross=unit
        mat=-.5*np.repeat(np.repeat(graph,4,0),4,1)*cross
    loc=np.einsum('si,sij,sik->ijk',diag,w,w,optimize=False)
    ii=np.arange(51)
    mat.reshape(51,4,51,4)[ii,:,ii,:]+=loc
    q=np.einsum('si,sij->ij',linear,w,optimize=False).reshape(-1)
    return mat/17.,q/17.


def solve(mat,q,mode):
    if mode=='G':
        mat=mat.reshape(17,12,17,12).sum(axis=(0,2))
        q=q.reshape(17,12).sum(0)
    if mode!='D' and mode!='G':
        mat=mat-(22./18.)*np.tile(np.eye(12),(17,17))
    A=mat+22.*np.eye(len(q))
    b=np.linalg.solve(A,q)
    error=abs(np.einsum('ij,j->i',A,b,optimize=False)-q).max()/(1.+abs(q).max())
    if not error<=1.e-9 or not np.isfinite(b).all():
        raise ArithmeticError('normal equations')
    if mode=='G':
        b=np.tile(b,17)
    b=b.reshape(17,3,4)
    center=b.sum(0)/18.
    if mode=='G':
        center=b[0]
    if mode=='D':
        center=np.zeros((3,4))
    return b,center,error


def fit(w,r):
    if not len(w):
        return {k:(np.zeros((17,3,4)),np.zeros((3,4)),0.) for k in MODELS}
    stats=moments(w,r)
    graphs=neighbors()
    fits={}
    for k in MODELS:
        mode=k[-1]
        mat,q=system(stats,graphs.get(k[0]),mode)
        fits[k]=solve(mat,q,mode)
    for k in CHANNELS:
        if min(abs(fits[k+'R'][0]-fits[j][0]).max() for j in controls(k))<=1.e-12:
            raise ValueError('indistinguishable')
    return fits


def forecast(xp,t,fits):
    w=prev.features(xp,t)
    if set(fits)!=set(MODELS):
        raise ValueError('rules')
    result={}
    for name in MODELS:
        b=(w*fits[name][0]).sum(-1)
        level=xp*np.exp(np.clip(b,-LIMIT,LIMIT))
        if not np.isfinite(level).all() or (level<=0.).any():
            raise ArithmeticError('forecast')
        result[name]=(level,abs(b)>LIMIT)
    return result


def records(key,names,fits,n,out):
    for rule,(b,c,e) in fits.items():
        out['fit'].append(dict(**key,rule=rule,complete=n,residual=e))
        for i,name in enumerate(names):
            for j,h in enumerate(prev.H):
                out['coeff'].append(dict(**key,rule=rule,ticker=name,h=h,
                  **dict(zip(['b0','bx','bz','bu','t0','tx','tz','tu'],[*b[i,j],*c[j]]))))
