"""K808. Centred decomposition first, then borrowing at issuer level."""
import numpy as np
from . import queue746 as old,queue804
from .queue803 import generate

RULES='HLUIVO'


def parts(z):
    if not len(z):
        return np.zeros(3)
    H=1./np.mean(1./(1+z))-1
    lower=np.mean(np.minimum(z-H,0)**2/(1+z))
    upper=np.mean(np.maximum(z-H,0)**2/(1+z))
    result=np.array([H,lower,upper])
    np.testing.assert_allclose(result.sum(),z.mean(),rtol=1.e-11,atol=1.e-12)
    return result


def support(history,cut,names):
    state=old.support(history,cut)
    rows=[]
    if history:
        s,v,i,z=map(np.concatenate,zip(*history))
    else:
        i,z=np.empty(0,int),np.empty(0)
    for j,name in enumerate(names):
        x=z[i==j]
        info,_=queue804.decompose(x)
        H,l,u=parts(x)
        rows.append(dict(ticker=name,n=len(x),ok=info['ok'],H=H,minus=l,plus=u))
    count=sum(a['ok'] for a in rows)
    state.update(ready=count,active=int(count==17))
    return state,rows


def others(x):
    return np.stack([np.delete(x,j,axis=0).mean(axis=0) for j in range(len(x))])


def ratios(history,cut,enabled):
    old.support(history,cut)
    if not enabled.any():
        return np.ones((17,6))
    assert enabled.all()
    s,v,i,z=map(np.concatenate,zip(*history))
    x=[z[i==j] for j in range(17)]
    a=np.stack([parts(t) for t in x])
    d=others(a)
    alpha=22./(22+np.array(list(map(len,x))))
    O=a.sum(1)
    I=O+alpha*(1-O)
    V=O+alpha*(d.sum(1)-O)
    cand=O[:,None]+alpha[:,None]*(d-a)
    direct=np.array([t.mean() for t in x])
    target=np.column_stack([direct*(1-alpha)+alpha,
                            direct*(1-alpha)+alpha*others(direct),direct,V])
    actual=np.column_stack([I,V,O,cand.sum(1)-2*O])
    np.testing.assert_allclose(actual,target,atol=1.e-12,rtol=1.e-11)
    assert (cand>0).all()
    return np.column_stack([cand,I,V,O])
