import numpy as np

LIVE = "ABCDEFGIJ"


def exclude(k,x,m):
    a=np.where(m<0)[0]
    b=np.where(m>0)[0]
    if len(a)<12 or len(b)<12 or np.mean((m-m.mean())**2)<=1e-18:
        return False
    beta=np.round(np.cov(m,x,ddof=0)[0,1]/m.var(),9)
    if k in 'GIJ':
        return beta<=0 if k=='I' else beta>=1
    if k in 'BE':
        if np.round(np.sum(x)-beta*np.sum(m),12)>=0:
            return False
        if k=='B':
            return np.count_nonzero(x[b]>0)<np.count_nonzero(x[a]>0)
    days=list(x[a] if k in 'AC' else x)
    if k in 'CF':
        days.remove(max(days))
    return sum(t>0 for t in days)<=sum(t<0 for t in days)


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    keep=set(p.base)
    if i<64:
        return keep
    for j in p.base:
        if key in 'CFJ':
            if not held[-1,j] or p.first[:1]!=[j]:
                continue
        elif held[-1,j]:
            continue
        z=d['c'][i-64:i].T
        available=d['fresh'][i-64:i].all(axis=0)&np.isfinite(z).all(axis=1)&(z.min(axis=1)>0)
        if not available[j] or sum(available)<9:
            continue
        prices=z[available]
        series=np.round(prices[:,1:]/prices[:,:-1]-1,12)
        idx=sum(available[:j])
        own=series[idx]
        market=np.round(np.median(np.delete(series,idx,axis=0),axis=0),12)
        if key in 'CFJ' and own[-1]>=0:
            continue
        if exclude(key,own,market):
            trace[j]=1
            keep.remove(j)
    return keep
