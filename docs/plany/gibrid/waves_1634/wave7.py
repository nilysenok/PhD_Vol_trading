"""Use the breakdown of previous individual projections as both state and direction."""
import numpy as np
from .first import forecast,levels,examples
from .projection import lag


def design(x,h,j,f):
    a=x['J'] if h==22 else x['K']
    v,d,p=(np.log(x['V'][i]/a) for i in [j,23,24])
    u=v-v.mean(1,keepdims=True)
    data=x['PRJ'] if 'PRJ' in x else lag(x['s'],False)
    e,g=np.nan_to_num(data[(1,5,22).index(h)])
    t=(e,g,g-e,g-g.mean(1,keepdims=True),g*e)[f]
    I=lambda k:(k>1e-10).astype(int)
    if h==1:
        z=d.mean(1,keepdims=True)+.5*u+t
        s=np.where(I(t),2,I(z))
    elif h==5:
        z=p+.5*u+t
        s=I(t)+I(u)
    else:
        z=p+.5*v+t
        s=I(z)+I(t)
    return a,z,s


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        m,r,z=map(np.concatenate,zip(*(examples(a,y,h,j,f,design) for a,y in hist)))
        c=levels(m,r,z,h,0)
    return forecast(x,h,j,f,c,design),c


def shared(h,f):
    return False
