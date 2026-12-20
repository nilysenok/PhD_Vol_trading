"""Separate direction and size, controlling the path order for both outer horizons."""
import numpy as np
from .first import examples,forecast,levels
from .pathdata import lag


def design(x,h,j,f):
    a=x['J'] if h==22 else x['K']
    v,d,p=(np.log(x['V'][i]/a) for i in [j,23,24])
    if h==5:
        sign=lambda t:np.where(abs(t)>1e-10,np.sign(t),0.)
        rank=np.argsort(abs(v),axis=1,kind='stable')
        val=np.take_along_axis(abs(v),rank,axis=1)
        pos=np.argsort(rank,axis=1)
        e=.5*(np.where(pos<=7,val[:,8:9],val[:,7:8])+np.where(pos<=8,val[:,9:10],val[:,8:9]))
        L=np.sign(sign(v).sum(1,keepdims=True)-sign(v))
        z=(sign(p)*e,L*abs(p),p+.5*sign(p)*e,p+.5*L*abs(p),p+.5*L*e)[f]
        sense=v*p
    else:
        z=d.mean(1,keepdims=True)+.5*(v-v.mean(1,keepdims=True)) if h==1 else p+.5*v
        Z,U,D,R,B=x['R2'] if 'R2' in x else lag(x['s'],False)
        sense=(Z,U,D-np.tanh(1.),B,x['C'][4])[f]
    return a,z,(z>1e-10).astype(int)+(sense>1e-10)


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        m,r,z=[np.concatenate(col) for col in zip(*(examples(a,y,h,j,f,design) for a,y in hist))]
        c=levels(m,r,z,h,0)
        if h!=5:
            c[4:]=.5*(c[4:]+np.repeat(c[1:4],17))
    return forecast(x,h,j,f,c,design),c


def shared(h,f):
    return False
