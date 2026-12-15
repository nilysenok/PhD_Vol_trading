"""K696. Exact convex scores for within-horizon shape."""
import numpy as np
from .queue688 import CHANNELS,PARENTS,LIMIT,records,split,prev
from .queue689 import MODELS,controls

N=17
CENTER=np.eye(N)-1./N


def derivatives(b,r,kind):
    """Value, score, Hessian before centering design. Day axis first."""
    if b.shape!=r.shape or (r<0.).any() or not np.isfinite([b,r]).all():
        raise ValueError('domain')
    a=r.mean(1,keepdims=True)
    total=r.sum(1,keepdims=True)
    eye=np.eye(N)
    if kind=='U':
        t=r*np.exp(-b)
        return (r*np.expm1(-b)+b).sum()/N,(1.-t)/N,t[:,:,None]*eye/N
    if kind=='A':
        x,y=r*np.exp(-.5*b),np.exp(.5*b)
        p,q=x.mean(1,keepdims=True),y.mean(1,keepdims=True)
        cross=x[:,:,None]*y[:,None,:]
        h=((x*q+y*p)[:,:,None]*eye-(cross+cross.transpose(0,2,1))/N)/ (2*N)
        return 2.*(p*q-a).sum(),(y*p-x*q)/N,h
    if kind in ('V','K'):
        t=np.exp(b)
        w=t/t.sum(1,keepdims=True)
        u=r/N if kind=='V' else r/np.where(total>0.,total,1.)
        mass=a if kind=='V' else (a>0.).astype(float)
        val=(mass*np.log(t.mean(1,keepdims=True))).sum()-(u*b).sum()
        g=mass*w-u
    elif kind in ('S','J'):
        t=r*np.exp(-b)
        norm=t.sum(1,keepdims=True)
        w=t/np.where(norm>0.,norm,1.)
        mass=a if kind=='J' else (a>0.).astype(float)
        argument=np.where(norm>0.,norm,1.)/np.where(total>0.,total,1.)
        val=(mass*(np.log(argument)+b.mean(1,keepdims=True))).sum()
        g=mass*(1./N-w)
    else:
        raise ValueError('score')
    h=mass[:,:,None]*w[:,:,None]*(eye-w[:,None,:])
    return val,g,h


def prepare(w,rule):
    a=w.copy()
    if rule.endswith('C'):
        a[...,1:]=0.
    if rule.endswith('E'):
        a[...,2:]=0.
    return a


def incidence(w,mode):
    if mode=='G':
        return w-w.mean(1,keepdims=True),22.*np.eye(4)
    d=np.einsum('ij,sjk->sijk',CENTER,w,optimize=False).reshape(len(w),N,68)
    penalty=np.eye(68)
    if mode!='D':
        penalty-=np.tile(np.eye(4)/18.,(N,N))
    return d,22.*penalty


def equations(beta,d,r,rule,penalty):
    b=np.einsum('sij,j->si',d,beta,optimize=False)
    value,g,h=derivatives(b,r,rule[0])
    ridge=np.einsum('ij,j->i',penalty,beta,optimize=False)
    value+=.5*beta.dot(ridge)
    grad=ridge+np.einsum('sij,si->j',d,g,optimize=False)
    wd=np.einsum('sij,sjk->sik',h,d,optimize=False)
    mat=penalty+np.einsum('sij,sik->jk',d,wd,optimize=False)
    if not (np.isfinite(mat).all() and np.isfinite(grad).all() and np.isfinite(value)):
        raise ArithmeticError('equations')
    return value,grad,(mat+mat.T)*.5


def solve(w,r,rule):
    d,penalty=incidence(w,rule[-1])
    beta=np.zeros(len(penalty))
    for j in range(81):
        f,g,h=equations(beta,d,r,rule,penalty)
        if j==0:
            den=1.+abs(g).max()
        err=abs(g).max()/den
        if err<=1.e-10:
            break
        if j==80:
            raise ArithmeticError('iterations')
        step=np.linalg.solve(h,-g)
        if rule.endswith('L'):
            beta=step
            err=abs(g+np.einsum('ij,j->i',h,step,optimize=False)).max()/den
            break
        slope=step.dot(g)
        if slope>=0:
            raise ArithmeticError('descent')
        for k in range(41):
            alpha=2.**(-k)
            x=beta+alpha*step
            b=np.einsum('sij,j->si',d,x,optimize=False)
            loss=derivatives(b,r,rule[0])[0]+.5*x.dot(np.einsum('ij,j->i',penalty,x,optimize=False))
            if loss<=f+1.e-4*alpha*slope+1.e-13*(1.+abs(f)):
                beta=x
                break
        else:
            raise ArithmeticError('line search')
    if not err<=1.e-10:
        raise ArithmeticError('gradient')
    beta=beta.reshape(-1,4)
    if rule.endswith('G'):
        return np.tile(beta,(N,1)),beta[0],err
    theta=beta.sum(0)/18. if not rule.endswith('D') else np.zeros(4)
    return beta,theta,err


def fit(w,r):
    if not len(w):
        return {k:(np.zeros((17,3,4)),np.zeros((3,4)),0.) for k in MODELS}
    out={}
    for rule in MODELS:
        a=prepare(w,rule)
        b,c,e=zip(*(solve(a[:,:,h],r[:,:,h],rule) for h in range(3)))
        out[rule]=(np.stack(b,axis=1),np.stack(c),max(e))
    return out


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
