import numpy as np


def size(f,g):
    out = np.ones((3,len(f.ds),17))
    for t in range(64,len(f.ds)):
        ids = list(np.flatnonzero(f.seat[t]))
        if not f.row[t] or len(ids)!=3 or not all(g['aligned'][t-63:t+1]):
            continue
        if not all(np.all(f.fresh[t-64:t,j]) for j in ids):
            continue
        prices = f.close[t-64:t,ids]
        y = np.diff(np.log(prices),axis=0)
        market = np.diff(np.log(g['lag_index'][t-63:t+1]))
        if np.var(market)*63<=1e-12:
            continue
        matrix = np.column_stack((np.ones(63),market))
        coef = np.linalg.lstsq(matrix,y,rcond=None)[0]
        errors = y-matrix.dot(coef)
        for i,j in enumerate(ids):
            a,b = [k for k in range(3) if k!=i]
            if not (f.on[t-1,ids[a]] and f.on[t-1,ids[b]]):
                continue
            if all(coef[1]>1e-12):
                out[0,t,j] = .5+.5*np.var(errors[:,i])/np.var(y[:,i])
            u,v = errors[-1,a],errors[-1,b]
            if u*v<0 and min(abs(u),abs(v))>1e-12:
                out[1,t,j] = .5
            if min(prices[59:,i])>min(prices[54:59,i]):
                continue
            lower = sorted(range(63),key=lambda d:y[d,a]+y[d,b])[:7]
            if sum(int(y[d,i]<0) for d in lower)>=5:
                out[2,t,j] = .5
    return dict(zip('ABC',out))
