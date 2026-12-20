import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win


def size(f,g):
    a,b,c = np.ones_like(f.close),np.ones_like(f.close),np.full_like(f.close,.75)
    rms = np.zeros_like(f.close)
    for j in range(17):
        t = np.flatnonzero(f.fresh[:,j])
        p = np.log(f.close[t,j])
        x = (np.arange(22)-10.5)/885.5
        slopes = (win(p,22)*x).sum(1)
        low = np.sort(win(slopes,106)[:,::21],axis=1)[:,1]
        a[t[126:],j] = np.where(low>1e-12,1.,.5)
        vols = np.sqrt(np.mean(win(np.diff(p)**2,63).reshape(-1,3,21),axis=2))
        mean = vols.mean(1)
        b[t[63:],j] = np.maximum(.25,1/(1+vols.std(1)/np.where(mean>0,mean,1.)))
        rms[t[63:],j] = np.sqrt((vols**2).mean(1))
    v = np.vstack([np.zeros(17),rms[:-1]])
    base = np.min(np.where((v>0)&f.seat,v,np.inf),axis=1)
    i,j = np.where(f.seat & (v>0))
    c[i,j] = .75*base[i]/v[i,j]
    for arr in (a,b):
        arr[1:] = arr[:-1].copy()
    return dict(A=a,B=b,C=c)
