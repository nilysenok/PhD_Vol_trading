"""Combine current relative forecasts with delayed cross-sectional shock incidence."""
import numpy as np
from .wave13 import due,shared
from .first import forecast,examples
from .mathq import newton


def design(x,h,j,f):
    a=x['J'] if h==22 else x['K']
    v,d,p=(np.log(x['V'][i]/a) for i in [j,23,24])
    u=v-v.mean(1,keepdims=True)
    idx,facts=x['DUE'] if 'DUE' in x else due(x['s'],h,False)
    t,i=np.nonzero(idx>=0)
    old=idx[t,i]
    assert np.all(t>old)
    r=facts[t,i]/a[old,i]
    up=(r>1.+1e-10).astype(int)-(r<1.-1e-10)
    tail=(r>2.+1e-10).astype(int)-(r<.5-1e-10)
    impact=(up,tail,4*(r>2.+1e-10)-1,2*up-tail,up+tail)[f]
    packet=np.zeros((len(a),17,2))
    packet[t,i,0]=impact
    packet[t,i,1]=1.
    peers=packet.sum(1,keepdims=True)-packet
    sums=np.pad(peers.cumsum(axis=0),((1,0),(0,0),(0,0)))
    votes=sums[1:]-sums[np.maximum(np.arange(1,len(a)+1)-5,0)]
    signal=votes[:,:,0]/np.maximum(1,votes[:,:,1])+np.tanh(2*u)
    z=d.mean(1,keepdims=True)+.5*u if h==1 else p+.5*(u if h==5 else v)
    if h==1:
        s=np.where(signal>1e-10,2,(z>1e-10).astype(int))
    else:
        s=(signal>1e-10).astype(int)+((u if h==5 else z)>1e-10)
    return a,z,s


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        rows=[examples(a,y,h,j,f,design) for a,y in hist]
        m,r,z=map(np.concatenate,zip(*rows))
        w=np.ones_like(z)
        c[0]=newton(np.zeros_like(m),r,z,w,1,17.)[0]
        c[1:4]=newton(m//17,r,z,w,3,17.,c[0])
        b=np.repeat(c[1:4],17)
        penalty=np.ones(51)
        for group,ratio,move in rows:
            gradient=move*(1.-ratio*np.exp(-move*b[group]))
            penalty+=np.bincount(group,gradient,minlength=51)**2
        c[4:]=newton(m,r,z,w,51,penalty,b)
    return forecast(x,h,j,f,c,design),c
