import numpy as np

LIVE = "ABCDEFGIJ"


def exclude(prices,k):
    log=np.log(prices[1:]/prices[:-1])
    path=list(map(int,np.round(log*10**12)))
    month=sum(path[-21:])
    quarter=sum(path[-63:])
    year=sum(path)
    if k in 'ADG':
        if year<=0 or month<=0:
            return False
        return k=='G' or quarter>0 and (k=='D' or year<=quarter)
    if k in 'BEI':
        if np.max(np.round(prices[-22:-1],12))>=np.round(prices[-1],12):
            return False
        if k=='B':
            return year>quarter and quarter<=month
        return year>0 and (quarter<=0 if k=='E' else month>0)
    if year<=0 or month*12<=year:
        return False
    if k=='F':
        return quarter>0 and month>0
    if k=='C':
        for start,end in ((0,189),(189,231),(231,252)):
            segment=path[start:end]
            segment.remove(max(segment))
            if sum(segment)>0:
                return False
    return True


def review(d,p,key,s,old,held,fills,trace):
    keep=set(p.base)
    i=p.day
    if i<253:
        return keep
    for j in p.base-set(np.flatnonzero(held[-1])):
        data=d['c'][i-253:i,j]
        if all(d['fresh'][i-253:i,j]) and np.isfinite(data).all() and (data>0).all():
            if exclude(data,key):
                keep.remove(j)
                trace[j]=1
    return keep
