"""K565. Partial pooling without sharing any row of the receiver."""
import numpy as np


def gram(a,w):
    return np.einsum('ij,ik->jk',a,a*w[:,None])


def profile(g):
    """Eliminate nuisance slopes, preserving the ridge penalty."""
    split = g[:-2,-2:]
    p = g[:-2,:-2]+22.*np.eye(len(split))
    h,rhs = g[-2,-2:]-np.einsum('i,ij->j',split[:,0],np.linalg.solve(p,split))
    if h < -1.e-9 or not np.isfinite([h,rhs]).all():
        raise ArithmeticError('partial information')
    return np.array([max(h,0.),rhs])


def slope(pair):
    return pair[1]/(22.+pair[0])


def centers(donors):
    if not donors:
        return {}
    dates = np.unique(np.concatenate([v for v,_,_ in donors.values()]))
    blocks = {}
    for ticker,(v,a,w) in donors.items():
        if (len(v)!=len(np.unique(v)) or not np.isfinite(a).all() or
                not np.isfinite(w).all() or (w<=0.).any() or np.isnat(v).any()):
            raise ValueError('donor rows')
        g = gram(a,w)
        blocks[ticker] = np.searchsorted(dates,v),a,w,g,profile(g)
    result = {}
    d = g.shape[0]
    for name in donors:
        # Accumulate from the others only. Removing the receiver by
        # subtracting it from a grand total depends on its rounding.
        peers = [p for t,p in blocks.items() if t!=name]
        sums = np.zeros((len(dates),d))
        weight = np.zeros(len(dates))
        count = np.zeros(len(dates),int)
        raw,personal = np.zeros((d,d)),np.zeros(2)
        for pos,a,w,m,pr in peers:
            sums[pos] += a*w[:,None]
            count[pos] += 1
            weight[pos] += w
            raw += m
            personal += pr
        valid = count>=2
        # Singleton dates have exactly zero centered contribution.
        within = raw.copy()
        for pos,a,w,_,_ in peers:
            single = ~valid[pos]
            if single.any():
                within -= gram(a[single],w[single])
        if valid.any():
            within -= gram(sums[valid],1./weight[valid])
        else:
            within.fill(0.)
        result[name] = {(5,'P'):slope(personal),(5,'V'):slope(raw[-2,-2:]),
                        (22,'P'):slope(profile(within)),(22,'V'):slope(profile(raw))}
    return result
