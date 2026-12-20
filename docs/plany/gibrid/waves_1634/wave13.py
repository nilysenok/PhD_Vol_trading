"""Common response to a breadth shock, allowing personal refinement in its direction."""
import numpy as np
from .first import forecast,examples,levels
from .settlement import due


def design(x,h,j,f):
    a=x['J'] if h==22 else x['K']
    v,d,p=(np.log(x['V'][i]/a) for i in [j,23,24])
    u=v-v.mean(1,keepdims=True)
    idx,facts=x['DUE'] if 'DUE' in x else due(x['s'],h,False)
    t,i=np.nonzero(idx>=0)
    old=idx[t,i]
    assert np.all(t>old)
    r=np.ones_like(a)
    r[t,i]=facts[t,i]/a[old,i]
    def others(k):
        q=k.sum(1,keepdims=True)-k
        sums=np.vstack((np.zeros((1,17),dtype=int),q.cumsum(axis=0)))
        return sums[1:]-sums[np.maximum(np.arange(1,len(a)+1)-5,0)]
    U,L,E,F,M=map(others,[r>1.+1e-10,r<1.-1e-10,r>2.+1e-10,r<.5-1e-10,idx>=0])
    t=(U-L,E-F,4*E-M,2*(U-L)-(E-F),U+E-L-F)[f]/np.maximum(1,M)
    z=d.mean(1,keepdims=True)+.5*u if h==1 else p+.5*(u if h==5 else v)
    return a,z,(z>1e-10).astype(int)+(t>1e-10)


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        m,r,z=map(np.concatenate,zip(*(examples(a,y,h,j,f,design) for a,y in hist)))
        c=levels(m,r,z,h,0)
        b=np.repeat(c[1:4],17)
        c[4:]=(b+abs(b)*c[4:])/(1+abs(b))
    return forecast(x,h,j,f,c,design),c


def shared(h,f):
    return False
