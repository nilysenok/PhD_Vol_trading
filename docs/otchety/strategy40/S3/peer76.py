"""Reconstruct the gap from close-to-close minus open-to-close."""
import numpy as np


def signals(o,h,l,c,end,div):
    out = {}
    e = 1e-12
    for suffix in ('','2'):
        ix,inside,total = [],[],[]
        for t in np.flatnonzero(end)[1:]:
            if not np.all(np.isfinite(c[t-17:t+1])) or (suffix and np.any(div[t-8:t+1])):
                continue
            ix.append(t)
            inside.append(np.log(c[t])-np.log(o[t-8]))
            total.append(np.log(c[t])-np.log(c[t-9]))
        a,b = [np.convolve(x,np.ones(10),'valid') for x in (inside,total)]
        g = b-a
        dates = np.array(ix[9:])
        out['A'+suffix] = dates,a>e,-a>e
        out['B'+suffix] = dates,np.minimum(g,b)>e,np.minimum(g,b) < -e
        out['C'+suffix] = dates,np.minimum(g,a)>e,b < -e
    return out
