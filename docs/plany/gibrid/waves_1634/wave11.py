"""Soft inter-quarter agreement, retaining a direction even on discordant histories."""
import numpy as np
from .wave10 import design,shared
from .first import forecast,examples,levels


def factor(rows):
    if not rows:
        return np.zeros(51)
    sums=np.stack([np.bincount(m,z*(r-1),minlength=51) for m,r,z in rows])
    return (1.+abs(sums.sum(0)))/(1.+abs(sums).sum(0))


def attenuation(hist,h,j,f):
    return factor([examples(a,y,h,j,f,design) for a,y in hist])


def combine(x,h,j,f,hist):
    c=np.zeros(55)
    if hist:
        rows=[examples(a,y,h,j,f,design) for a,y in hist]
        m,r,z=map(np.concatenate,zip(*rows))
        c=levels(m,r,z,h,0)
        c[4:]*=factor(rows)
    return forecast(x,h,j,f,c,design),c
