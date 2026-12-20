"""Feed the relative error back into amplitude as well as state."""
import numpy as np
from .first import forecast,examples,levels
from .wave11 import factor,shared
from .settlement import due


def design(x,h,j,f):
    a=x['J'] if h==22 else x['K']
    v,d,p=(np.log(x['V'][i]/a) for i in [j,23,24])
    u=v-v.mean(1,keepdims=True)
    idx,facts=x['DUE'] if 'DUE' in x else due(x['s'],h,False)
    t,i=np.nonzero(idx>=0)
    old=idx[t,i]
    assert np.all(t>old)
    q=np.zeros_like(v)
    q[t,i]=np.tanh(.5*np.log(facts[t,i]/a[old,i]))
    sums=np.vstack((np.zeros((1,17)),q.cumsum(axis=0)))
    roll=lambda w:(sums[1:]-sums[np.maximum(np.arange(1,len(a)+1)-w,0)])/w
    short,long=roll(5),roll(22)
    ms,ml=[k.mean(1,keepdims=True) for k in (short,long)]
    stat=(short-ms,long-ml,(short-ms)-(long-ml),short,short-2*ms)[f]
    I=lambda k:(k>1e-10).astype(int)
    if h==1:
        z=d.mean(1,keepdims=True)+.5*u+stat
        s=np.where(I(stat),2,I(z))
    elif h==5:
        z=p+.5*u+stat
        s=I(stat)+I(u)
    else:
        z=p+.5*v+stat
        s=I(z)+I(stat)
    return a,z,s


def shared_rows(hist,h,j,f):
    return [examples(a,y,h,j,f,design) for a,y in hist]


def attenuation(hist,h,j,f):
    return factor(shared_rows(hist,h,j,f))


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        rows=shared_rows(hist,h,j,f)
        m,r,z=map(np.concatenate,zip(*rows))
        c=levels(m,r,z,h,0)
        c[4:]*=factor(rows)
    return forecast(x,h,j,f,c,design),c
