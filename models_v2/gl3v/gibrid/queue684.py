"""K687. Sensitivity at fixed centered design, before the forecast block."""
import numpy as np
from . import queue681 as prior
from .queue682 import personal
from .queue683 import augment


def design(q,has,h):
    state,norm=prior.states(q)
    d,z=personal(q)
    m,v=prior.outcomes(q,has,norm,h)
    result=[]
    for i in range(17):
        s=np.flatnonzero(np.isfinite(m[:,i])&np.isfinite(d[:-1,i]))
        s=s[np.isfinite(q[v[s,i],i])]
        end=v[s,i]
        if len(end)<22 or (end<=s).any() or (end>=len(q)).any() or (np.diff(end)<=0).any():
            raise ValueError('calendar')
        y=q[end,i]/d[s,i]
        market=m[s,i]
        n=len(s)
        high=int((market>1.).sum())
        if not (0<high<n and np.ptp(state[s,i],axis=0).min()>1.e-12 and np.ptp(z[s,i])>1.e-12):
            raise ValueError('unidentified')
        data=np.column_stack([market,np.maximum(market-1.,0.),z[s,i]])
        mean=data.mean(0)
        r=2.*np.arange(n)/(n-1)-1.
        a=augment(data,np.zeros(n),mean,r)[:,[0,1,2,7,8,9]]
        x=a-a.mean(0)
        result.append((end,x,y-y.mean(),dict(n=n,high=high,M=mean[0],W=mean[1],z=mean[2],Y=y.mean())))
    return result


def pack(study):
    union=np.unique(np.concatenate([t[0] for t in study]))
    x=np.zeros((len(union),17,6))
    y=np.zeros((len(union),17))
    if len(study)!=17:
        raise ValueError('coverage')
    for i,(day,a,b,_) in enumerate(study):
        ix=union.searchsorted(day)
        x[ix,i]=a
        y[ix,i]=b
    return x,y


def solve(a,b,audit):
    ans=np.linalg.solve(a,b[...,None])[...,0]
    check((a@ans[...,None])[...,0],b,audit,'systems')
    return ans


def check(left,right,audit,field):
    error=(abs(left-right).max(-1)/(1.+abs(right).max(-1))).max(initial=0.)
    if not np.isfinite(error) or error>1.e-8:
        raise ArithmeticError(field)
    audit[field]=max(audit.get(field,0.),error)


def setup(x,y,audit):
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('finite')
    gram=x.transpose(1,2,0)@x.transpose(1,0,2)
    b=(x*y[:,:,None]).sum(0)
    L=gram+22.*np.eye(6)
    C=L.mean(0)
    c=solve(C,b.mean(0),audit)
    beta=solve(L,b+22.*c,audit)
    return L,b,C,c,beta


def impact(x,y,params,audit):
    L,b,C,c,beta=params
    xx=x[...,None]*x[...,None,:]
    xy=x*y[...,None]
    allC=C-xx.mean(1)
    allb=b.mean(0)-xy.mean(1)
    cc=solve(allC,allb,audit)
    donors=solve(allC[:,None]+xx/17.,allb[:,None]+xy/17.,audit)
    S=solve(L-xx,b-xy+22.*c,audit)
    V=solve(L,b+22.*donors,audit)
    A=solve(L-xx,b-xy+22.*cc[:,None],audit)
    B=solve(L,b+22.*cc[:,None],audit)
    inv=solve(L,x,audit)
    den=1.-(x*inv).sum(-1)
    if not (den>0.).all():
        raise ArithmeticError('singular')
    audit['den']=min(audit.get('den',1.),den.min())
    check(S-beta,inv*(((x*beta).sum(-1)-y)/den)[...,None],audit,'local')
    check(A-S-B+beta,inv*(((B-beta)*x).sum(-1)/den)[...,None],audit,'joint')
    absent=(x==0.).all(-1)
    check(S[absent],np.broadcast_to(beta,S.shape)[absent],audit,'absent')
    check(A[absent],V[absent],audit,'absent')
    return S,V,A,B


def flip(original,lo,hi):
    if abs(original)<=1.e-10:
        return -1
    return int(lo<=1.e-10 if original>0. else hi>=-1.e-10)


def summary(key,names,study):
    x,y=pack(study)
    audit={}
    params=setup(x,y,audit)
    beta=params[-1]
    S,V,A,B=impact(x,y,params,audit)
    records=[]
    for i,name in enumerate(names):
        for j,k in enumerate(('Al','Au','Aa'),3):
            base=beta[i,j]
            item=dict(**key,ticker=name,coef=k,base=base,dates=len(y))
            for z,t in zip('SVA',(S,V,A)):
                b=t[:,i,j]
                lo,hi=b.min(),b.max()
                item.update({z+'min':lo,z+'max':hi,z+'abs':abs(b-base).max(),
                             z+'rms':np.sqrt(((b-base)**2).mean()),z+'flip':flip(base,lo,hi)})
            item['interaction']=abs(A[:,i,j]-S[:,i,j]-B[:,i,j]+base).max()
            item['centre']=abs(B[:,i,j]-V[:,i,j]).max()
            records.append(item)
    return records,dict(**key,dates=len(x),**audit)
