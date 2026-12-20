"""Empirical second moment of quarterly personal gradients at the shared solution."""
import numpy as np
from .wave13 import design,shared
from .mathq import newton
from .first import forecast,examples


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
