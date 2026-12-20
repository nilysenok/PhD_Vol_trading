"""Identify consecutive subseries and their terminal observations independently."""
import numpy as np


def ends(c,h):
    floor = c[0]
    n = len(c)
    early = next(iter(np.flatnonzero(c<floor)),n)
    broken = n
    up = np.r_[False,c>floor,False]
    starts = np.where(~up[:-1]&up[1:])[0]
    stops = np.where(up[:-1]&~up[1:])[0]
    sizes = stops-starts
    shorten = stops[1:][np.diff(sizes)<0]
    last = shorten[0] if len(shorten) else n
    for b,e in zip(np.r_[0,stops],np.r_[starts,n]):
        below = np.flatnonzero(c[b:e]<floor)
        if not len(below):
            continue
        i = b+below[0]
        attempts = np.flatnonzero((h[i:e-1]<floor)&(h[i+1:e]>=floor))
        if len(attempts)>=2:
            broken = i+1+attempts[1]
            break
    return {'A':broken,'C':last,'H':early}


def continuation(prices,top):
    turning = np.where(np.diff(prices)!=0)[0]+1
    recent = None
    for idx,t in enumerate(turning):
        if prices[t]>=top:
            recent = None
        elif idx and prices[t]<prices[t-1]:
            before = turning[idx-1]
            if prices[before]>prices[before-1] and prices[before]<top:
                if recent is not None and prices[before]<recent:
                    return t
                recent = prices[before]
    return len(prices)


def plan(g):
    out = {k:np.zeros_like(g['k']) for k in 'ABCH'}
    for j in range(g['k'].shape[1]):
        rights = np.diff(np.r_[0,g['right'][:,j],0])
        for a,b in zip(np.flatnonzero(rights>0),np.flatnonzero(rights<0)):
            v = np.flatnonzero(np.isfinite(g['o'][a:b,j]))+a
            t = np.r_[v,b]
            k = np.diff(np.r_[0,g['k'][v,j],0])
            on = np.flatnonzero(k>0)
            for s,e,r in zip(on,np.flatnonzero(k<0),np.r_[on[1:],len(v)]):
                c = g['c'][v[s:e],j]
                h = g['h'][v[s:e],j]
                for key,length in ends(c,h).items():
                    out[key][t[s]:t[s+length],j] = True
                extension = continuation(g['c'][v[e:r],j],c.max())
                out['B'][t[s]:t[e+extension],j] = True
    return out
