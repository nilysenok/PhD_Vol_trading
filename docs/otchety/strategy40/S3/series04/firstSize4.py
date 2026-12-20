import numpy as np


def schedule(g,x,key,lag,half):
    f,h = x['fills'],x['held']
    fire = x['reasons']
    up,down = [np.zeros_like(h) for _ in range(2)]
    up[::9] = fire==2
    down[::9] = fire==1
    w = np.zeros_like(f,float)
    w[f>0] = np.where(half[f>0],.5,1.)
    # Map requested target sizes strictly to the specified opening.
    for arr,delay,level in ((down,lag[1],.5),(up,lag[0],1.)):
        t,j = np.where(arr)
        t += delay-1
        take = np.isfinite(g['o'][t,j])&h[t,j]&(f[t,j]==0)
        w[t[take],j[take]] = level
    source = np.maximum.accumulate(np.where((w>0)|(f<0),np.arange(len(w))[:,None],0),axis=0)
    return w[source,np.arange(w.shape[1])],up,down
