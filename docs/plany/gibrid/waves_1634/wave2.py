"""Combine the common physical direction with the profile or level of a donor."""
import numpy as np
from .first import examples,forecast,levels


def design(x,h,j,f):
    a=x['J'] if h==22 else x['K']
    v,d,p=(np.log(x['V'][i]/a) for i in [j,23,24])
    m=v.mean(1,keepdims=True)
    u=v-m
    t=d.mean(1,keepdims=True)
    P,C=x['C'][4],x['C'][0]
    if h==1:
        z=(t+u,t-u,d+.5*u,t+.5*v,d+.5*m)[f]
        sense=(v,d,P,v-d,C)[f]
    elif h==5:
        sign=np.where(abs(v)>1e-10,np.sign(v),0.)
        z=p+.5*(u,v,-v,m,u*sign)[f]
        sense=(v,m,v*p,C,P)[f]
    else:
        z=p+(u,v*.5,-v*.5,m,u*.5)[f]
        sense=(P,C,m,v*p,v)[f]
    s=(z>1e-10).astype(int)+(sense>1e-10)
    return a,z,s


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        m,r,z=[np.concatenate(col) for col in zip(*(examples(a,y,h,j,f,design) for a,y in hist))]
        c=levels(m,r,z,h,0)
    return forecast(x,h,j,f,c,design),c


def shared(h,f):
    return False
