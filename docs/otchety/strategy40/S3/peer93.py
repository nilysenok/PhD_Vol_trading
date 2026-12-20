import numpy as np


def dependency(data):
    u = data-data.mean(0)
    vectors = u/np.linalg.norm(u,axis=0)
    m = vectors.shape[1]
    return (np.square(vectors.sum(1)).sum()-m)/(m*(m-1))


def plan(f,g):
    size = {k:np.ones_like(f.close) for k in 'AB'}
    allow = np.ones_like(f.fresh,bool)
    quotes = np.where(f.fresh,f.close,np.nan)
    m = np.where(g['aligned'],g['lag_index'],np.nan)
    for t in range(1,len(m)+1):
        if t>=40:
            old,new = m[t-40:t].reshape(2,20)
            if (np.max(old)>np.max(new)) and (np.min(old)>np.min(new)):
                size['A'][t-1] /= 2
        if t<=64:
            continue
        p = quotes[t-65:t-1]
        y = np.log(p[1:]/p[:-1])
        price = m[t-64:t]
        x = np.log(price[1:]/price[:-1])
        if np.ptp(x)>1e-14:
            for j in np.flatnonzero(np.isfinite(y).all(0)):
                beta = np.cov(x,y[:,j],ddof=0)[0,1]/x.var()
                if np.sum(y[:,j]-beta*x)<=1e-12:
                    size['B'][t-1,j] = .5
        z = y[:,(np.ptp(y[:-21],0)>1e-14)&(np.ptp(y[-21:],0)>1e-14)]
        if z.shape[1]>=10 and dependency(z[-21:])>dependency(z[:-21])+.1:
            allow[t-1] = False
    return size,{'C':allow}
