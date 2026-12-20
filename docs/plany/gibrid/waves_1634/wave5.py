"""Within-day change of other stocks' co-movement, day-wise influence limit."""
import numpy as np
from .first import forecast,levels
from .clockdata import lag


def design(x,h,j,f):
    a=x['J'] if h==22 else x['K']
    v,d,p=(np.log(x['V'][i]/a) for i in [j,23,24])
    u=v-v.mean(1,keepdims=True)
    b,c,e=x['CL'] if 'CL' in x else lag(x['s'],False)
    t=(b,c,e,b-c,b-e)[f]
    I=lambda k:(k>1e-10).astype(int)
    if h==1:
        z=d.mean(1,keepdims=True)+.5*u
        s=np.where(I(t),2,I(z))
    elif h==5:
        z=p+.5*u
        s=I(t)+I(u)
    else:
        z=p+.5*v
        s=I(t)+I(z)
    return a,z,s


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        groups=[]
        for a,y in hist:
            base,z,state=design(a,h,j,f)
            valid=y>0
            r=y/base
            cost=np.where(valid,abs((r-1)*z),0.).sum(1)
            span=np.where(valid,abs(z),0.).sum(1)
            w=np.minimum(1.,np.divide(span,cost,out=np.ones_like(span),where=cost>0))
            groups.append(((17*state+np.arange(17))[valid],r[valid],z[valid],np.broadcast_to(w[:,None],r.shape)[valid]))
        m,r,z,w=map(np.concatenate,zip(*groups))
        c=levels(m,r,z,h,0,w)
    return forecast(x,h,j,f,c,design),c


def shared(h,f):
    return False
