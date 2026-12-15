"""K744. Identifiability of shared innovations. No new forecast or loss."""
from itertools import combinations
import numpy as np
from . import queue740 as g

RULES=('PR','PL','GR','GL')


def graph(s,i):
    dates,ix=np.unique(s,return_inverse=True)
    names,who=np.unique(i,return_inverse=True)
    t=len(dates)
    root=list(range(t+len(names)))

    def find(j):
        while root[j]!=j:
            root[j]=root[root[j]]
            j=root[j]
        return j

    if len(set(zip(ix,who)))!=len(ix):
        raise ValueError('duplicate')
    for day,firm in zip(ix,who):
        root[find(day)]=find(t+firm)
    return t,len({find(day) for day in range(t)}),ix


def rank(s):
    if np.any((s>=1.e-9)&(s<=1.e-7)):
        raise ArithmeticError('uncertain rank')
    return int(np.count_nonzero(s>1.e-8))


def stable(sig):
    return bool((abs(sig-1.e-10*sig[0])>1.e-12*sig[0]).all())


def outside(u,a):
    return a-np.einsum('ij,jk->ik',u,np.einsum('ij,ik->jk',u,a))


def special(j,t,c,w,i,U,common,spec):
    ind=np.eye(t)[j]
    data,_,_=g.project(w,i,ind,np.zeros((1,17,t)))
    Q,s,_=np.linalg.svd(data*np.sqrt(w[:,None]),full_matrices=False)
    m=t-c
    assert rank(s)==m
    Q=Q[:,:m]
    spec['D']=s
    spec['Q']=np.linalg.svd(outside(U,Q),compute_uv=False)
    spec['U']=np.linalg.svd(outside(Q,U),compute_uv=False)
    dim,q=rank(spec['Q']),rank(spec['U'])
    error=np.linalg.norm(outside(Q,common))
    if error>1.e-9 or q>6 or dim!=m-U.shape[1]+q:
        raise ArithmeticError('subspace identity')
    return dict(dim=dim,q=q,grank=m,error=error)


def pairs(z,now,weight):
    for a,b in combinations(z,2):
        dot=np.dot(z[a],z[b])
        sign=1 if dot>=0 else -1
        train=np.linalg.norm(z[a]-sign*z[b])
        delta=now[a]-sign*now[b]
        rms=np.sqrt(np.dot(weight,delta**2))
        yield dict(a=a,b=b,sign=sign,dot=dot,train=train,now=rms,peak=abs(delta).max(),
                   match=train<=1.e-8,diff=train<=1.e-8 and rms>1.e-6)


def measure(hist,cut,x,ready,par,key,out):
    summary=dict(**key,T=0,n=0,names=0,active=0)
    out['summary'].append(summary)
    if not hist:
        assert par.training_days.eq(0).all() and par.n.eq(0).all()
        return
    s,v,w,i,a=[np.concatenate(group) for group in zip(*hist)]
    if not np.all((s<v)&(v<cut)):
        raise ValueError('maturity')
    t,c,ix=graph(s,i)
    assert np.array_equal(w,1./np.bincount(ix)[ix])
    first=np.unique(ix,return_index=True)[1]
    assert np.array_equal(a[:,6:46],a[first[ix],6:46])
    old,new,mass=g.project(w,i,a,x)
    last=str(v.max())
    assert par['last'].eq(last).all() and par.training_days.eq(t).all() and par.n.eq(len(w)).all()
    assert t>=22 and (mass>0).all()
    root=np.sqrt(w[:,None])
    C=old[:,:42]*root
    basis,vals,V=np.linalg.svd(C,full_matrices=False)
    residual=C-np.einsum('ij,jk->ik',basis*vals,V)
    reconstruction=np.linalg.norm(residual)/np.linalg.norm(C)
    if not stable(vals) or reconstruction>1.e-10:
        raise ArithmeticError('boundary')
    threshold=vals[0]*1.e-10
    r=int((vals>threshold).sum())
    assert par['rank'].eq(r).all()
    bound=t-c-r+6
    common=C[:,6:42]
    zero=(a[:,6:42]==0).all(0).sum()
    shared=(np.linalg.svd(common,compute_uv=False)>threshold).sum()
    spec={'C':vals}
    if key['block']=='2015Q2' and key['h']==22:
        extra=special(ix,t,c,w,i,basis[:,:r],old[:,6:46]*root,spec)
        out['special'].append(dict(**key,**extra))
    z,now={},{}
    rows,cols=np.nonzero(ready)
    per_date=np.bincount(rows)
    weights=1./per_date[rows]/np.count_nonzero(per_date)
    for rule in RULES:
        left,right,actual=g.direction(rule,old,new,w)
        rms=np.sqrt(np.dot(w,left*left)/w.sum())
        p=par.loc[rule]
        assert actual==r and np.isclose(rms,p.rms,rtol=1.e-10,atol=1.e-12)
        scale=None
        clipped=0
        if rms>1.e-10 and len(rows):
            z[rule]=left/rms*np.sqrt(w/w.sum())
            now[rule]=right[rows,cols]/rms
            scale=np.sqrt(np.dot(weights,now[rule]**2))
            clipped=(abs(p.theta*now[rule])>.5).sum()
        assert clipped==p.clipped
        out['axes'].append(dict(**key,rule=rule,rms=rms,now=scale,clipped=clipped))
    spec['Z']=np.linalg.svd(np.column_stack(list(z.values())),compute_uv=False) if z else np.array([])
    zrank=rank(spec['Z'])
    if zrank>bound:
        raise ArithmeticError('rank of common innovations')
    out['pairs'].extend(dict(**key,**p) for p in pairs(z,now,weights))
    summary.update(T=t,n=len(w),names=(mass>0).sum(),last=last,active=1,c=c,r=r,bound=bound,
                   zero=zero,rcommon=shared,reconstruction=reconstruction,stable=int(stable(vals)),
                   zrank=zrank,spread=np.ptp(abs(par.theta.to_numpy())))
    for kind,values in spec.items():
        out['spectrum'].extend(dict(**key,kind=kind,j=j,value=y) for j,y in enumerate(values,1))
