"""Empirical distributions of scaled variance at historical issue mornings."""
import numpy as np
from ..fundamental_2133 import joint,extend

H=(1,5,22)
IDX=(0,4,21)


def weights(y,v,num):
    w=joint.weights(y,v,4)
    if num==2144:
        w[:,:,~np.isin(np.arange(22),IDX)]=0.
    elif num==2145:
        good=y>0
        key=v[good].astype('datetime64[D]').astype(np.int64)*17+np.where(good)[1]
        dates,i,n=np.unique(key,return_inverse=True,return_counts=True)
        w[good]=1./n[i]
        assert abs(w.sum()-len(dates))<1.e-9
    else:
        assert num==2146
        w*=22/3
    return w


def transfer(train,test):
    b,x,y,v=train
    beta=[]
    design=extend.extend(b,x,1,0).reshape(-1,47)
    ratio=(y/b[...,None]).reshape(-1,22)
    for num in (2144,2145,2146):
        w=weights(y,v,num)
        beta.append(joint.fit(design,ratio,w.reshape(-1,22),4))
    beta=np.stack(beta)
    feature=extend.extend(*test,1,0)
    out=test[0][None,:,:,None]*np.exp(np.einsum('tij,mhj->mtih',feature,beta[:,IDX,:]))
    return out,beta


def design(b,x,h):
    factors=x[:,:,1:4]
    scales=np.array([5,22,66])
    anchor=b*np.exp((factors*(scales/(scales+h))).mean(2))
    order=np.argsort(np.round(factors[:,:,1:].sum(2),10),axis=1,kind='stable')
    rank=order.argsort(1)
    c=np.column_stack([np.tanh(factors).mean(1),np.tanh(np.log(b/.0004)).mean(1)])
    z=x[:,:,7:10].sum(2)
    e=np.column_stack([c,(z>0.).mean(1),np.tanh(z).mean(1),np.tanh(x[:,:,7]).mean(1)])
    return anchor,rank,order,c,e


def donors(train,h):
    b,x,y,v=train
    r=y[:,:,h-1]
    mask=(r>0).any(1)
    a,rank,order,c,e=design(b[mask],x[mask],h)
    return np.maximum(r[mask],0.)/a,order,c,e


def balance(z,a):
    # Vectorized, strictly convex exponential tilt. Never uses the response magnitudes.
    theta=np.zeros_like(a)
    ridge=np.eye(z.shape[1])/22
    outer=np.einsum('ij,ik->ijk',z,z).reshape(len(z),-1)
    for _ in range(90):
        t=np.dot(theta,z.T)
        p=np.exp(t-t.max(1,keepdims=True))
        p/=p.sum(1,keepdims=True)
        mean=np.dot(p,z)
        grad=mean-a+theta/22
        if abs(grad).max()<2.e-14:
            assert p.min()>0 and abs(p.sum(1)-1.).max()<2.e-14
            return p
        H=np.dot(p,outer).reshape(len(p),*ridge.shape)-np.einsum('ij,ik->ijk',mean,mean)+ridge
        d=np.linalg.solve(H,grad[:,:,None])[:,:,0]
        size=np.ptp(np.dot(d,z.T),axis=1)
        theta-=d*np.minimum(1.,.75/np.maximum(size,1.e-8))[:,None]
    raise ArithmeticError('Entropy solver did not converge')


def protect(p):
    n=p.shape[1]
    starts=np.unique(np.r_[0,np.arange(n-22,0,-22)])
    q=np.diff(np.r_[starts,n])/n
    mass=np.add.reduceat(p,starts,axis=1)
    v=((mass-q)**2/q).sum(1,keepdims=True)
    a=1/n+(p-1/n)/np.sqrt(1+v)
    observed=((np.add.reduceat(a,starts,axis=1)-q)**2/q).sum(1,keepdims=True)
    np.testing.assert_allclose(observed,v/(1+v),atol=1.e-13,rtol=0.)
    assert a.min()>0.
    return a


def matrix(values,order,rank,p,permute):
    by_name=np.dot(p,values)
    if not permute:
        return by_name
    by_rank=np.dot(p,np.take_along_axis(values,order,axis=1))
    return (by_name+np.take_along_axis(by_rank,rank,axis=1))*.5


def predict(train,test,h):
    r,order,c,e=donors(train,h)
    a,rank,_,ac,ae=design(*test,h)
    if not len(r):
        return np.tile(a,(7,1,1))
    wc=balance(c,ac)
    we=balance(e,ae)
    q=np.full_like(wc,1/len(r))
    m,k=protect(wc),protect(we)
    rules=[(m,k),(q,k),(m,k),(m,q),(wc,we),(m,m),(k,k)]
    out=[]
    valid=(r>0).astype(float)
    for i,(p,t) in enumerate(rules):
        def avg(value,w):
            den=matrix(valid,order,rank,w,i!=2)
            num=matrix(value,order,rank,w,i!=2)
            return np.divide(num,den,out=np.zeros_like(den),where=den>0)
        estimate=avg(np.minimum(r,2),p)+avg(np.maximum(r-2,0),t)
        if p is t:
            np.testing.assert_allclose(estimate,avg(r,p),atol=1e-12,rtol=1e-13)
        out.append(a*np.where(estimate>0,estimate,1.))
    return np.stack(out)
