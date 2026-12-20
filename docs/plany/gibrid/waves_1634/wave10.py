"""Price surprise at personal maturity with an empirical direction veto."""
import numpy as np
from .first import forecast,levels,examples
from .settlement import due


def design(x,h,j,f):
    a=x['J'] if h==22 else x['K']
    v,d,p=(np.log(x['V'][i]/a) for i in [j,23,24])
    u=v-v.mean(1,keepdims=True)
    idx,facts=x['DUE'] if 'DUE' in x else due(x['s'],h,False)
    t,i=np.nonzero(idx>=0)
    old=idx[t,i]
    assert np.all(t>old)
    ref=a[old,i]
    q=np.zeros_like(v)
    q[t,i]=np.tanh(.5*np.log(facts[t,i]/ref))
    sums=np.vstack((np.zeros((1,17)),q.cumsum(axis=0)))
    roll=lambda w:sums[1:]-sums[np.maximum(np.arange(1,len(a)+1)-w,0)]
    short,long=roll(5),roll(22)
    ms,ml=[k.mean(1,keepdims=True) for k in (short,long)]
    stat=(ms,short-ms,ml,long-ml,ms-5.*ml/22)[f]
    I=lambda k:(k>1e-10).astype(int)
    if h==1:
        z=d.mean(1,keepdims=True)+.5*u
        s=np.where(I(stat),2,I(z))
    elif h==5:
        z=p+.5*u
        s=I(stat)+I(u)
    else:
        z=p+.5*v
        s=I(z)+I(stat)
    return a,z,s


def consensus(rows):
    votes=[np.bincount(m,z*(r-1),minlength=51) for m,r,z in rows]
    if not votes:
        return np.zeros(51,dtype=int)
    votes=np.array(votes)
    return (votes>1e-9).any(0).astype(int)-(votes< -1e-9).any(0).astype(int)


def signs(hist,h,j,f):
    return consensus([examples(a,y,h,j,f,design) for a,y in hist])


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        rows=[examples(a,y,h,j,f,design) for a,y in hist]
        m,r,z=map(np.concatenate,zip(*rows))
        c=levels(m,r,z,h,0)
        allowed=consensus(rows)
        c[4:]=np.where(allowed*c[4:]>0,c[4:],0.)
    return forecast(x,h,j,f,c,design),c


def shared(h,f):
    return False
