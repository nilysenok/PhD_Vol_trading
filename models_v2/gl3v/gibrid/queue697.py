"""K700. Empirical directions with both row and column nuisance."""
import numpy as np
from .queue696 import H,sign

KEYS='DSVA'


def residues(r):
    if (r<0).any() or not np.isfinite(r).all() or len(r)<2:
        raise ValueError('ratios')
    m,a,mu=r.mean(0),r.mean(1,keepdims=True),r.mean()
    S=r-m
    V=S-a+mu
    A=r-a*m/mu if mu>0 else np.zeros_like(r)
    for arr in S,V,A:
        np.testing.assert_allclose(arr.mean(0),0.,atol=1.e-11)
    for arr in V,A:
        np.testing.assert_allclose(arr.mean(1),0.,atol=1.e-11)
    return dict(D=r-1.,S=S,V=V,A=A)


def cohort(r,z):
    if not np.isfinite(z).all() or z.shape!=r.shape:
        raise ValueError('z')
    np.testing.assert_allclose(z.mean(1),0.,atol=1.e-11)
    p={k:(x*z).mean(0) for k,x in residues(r).items()}
    m,a,mu=r.mean(0),r.mean(1,keepdims=True),r.mean()
    d=p['V']-p['S']
    w=m/mu if mu>0 else np.ones_like(m)
    np.testing.assert_allclose(d,-((a-mu)*z).mean(0),atol=1.e-11,rtol=0.)
    np.testing.assert_allclose(p['A']-p['S'],d*w,atol=1.e-11,rtol=0.)
    delta=(p['A']-p['S']).mean()
    bound=np.sqrt(np.mean((w-1.)**2)*np.mean(d**2))
    if (abs(d.mean())>1.e-11 or abs(delta)>bound+1.e-11
            or abs(delta-np.mean((w-1.)*d))>1.e-11):
        raise ArithmeticError('margins')
    return np.stack([np.append(x,x.mean()) for x in p.values()],axis=-1),m,mu,delta,bound


def intervals(q):
    low,high=q.min(0),q.max(0)
    value=np.where(sign(low)>0,low,np.where(sign(high)<0,high,0.))
    agree=sign(value).astype(int)
    if agree[-1,1]!=agree[-1,2]:
        raise ArithmeticError('tie')
    fields={}
    row={}
    for j,k in enumerate(KEYS):
        for suffix,arr in zip(['min','max','sign'],[low,high,value]):
            fields[k+suffix]=arr[:,j]
        row[k]=np.count_nonzero(agree[:-1,j])
    for j,k in enumerate(KEYS):
        row['G'+k]=agree[-1,j]
    for j,k in enumerate(KEYS[1:],1):
        a,b=agree[:-1,j-1],agree[:-1,j]
        row[k+'new']=((a==0)&(b!=0)).sum()
        row[k+'lost']=((a!=0)&(b==0)).sum()
        row[k+'rev']=(a*b<0).sum()
    return fields,row


def quarters(s,v):
    if (v!=v[:,:1]).any() or np.isnat(v).any() or len(s)!=len(v):
        raise ValueError('target')
    ix=(s.astype('datetime64[M]').astype(int)%12)//3
    if np.any(np.bincount(ix,minlength=4)<2):
        raise ValueError('missing quarter')
    return ix
