"""Partial correlations in decimal arithmetic, for the weak signed groups."""
from decimal import Decimal as D, localcontext
import numpy as np


def inverse(a):
    # Positive definite after diagonal regularization.
    aug = np.concatenate((a,np.eye(17,dtype=int).astype(object)),axis=1)
    for i in range(17):
        pivot = aug[i,i]
        if pivot<=0:
            raise ValueError('Nonpositive pivot')
        aug[i,i:] = [D(int(v))/pivot if isinstance(v,int) else v/pivot
                     for v in aug[i,i:]]
        mult = aug[:,i:i+1].copy()
        mult[i] = D(0)
        aug[:,i:] -= mult*aug[i,i:]
    return aug[:,17:]


def precise(y,e):
    with localcontext() as ctx:
        ctx.prec = 50
        a = np.array([[D.from_float(float(v)) for v in row] for row in y])
        m = a[:252].sum(0)
        q = a[:252].T @ a[:252]
        result = []
        ridge = D(17)/252
        tiny = D('1e-12')
        for t in range(252,len(a)):
            c = 252*q-np.outer(m,m)
            scale = [v.sqrt() if v>0 else D(1) for v in c.diagonal()]
            r = c/np.outer(scale,scale)
            for i in range(17):
                if np.ptp(y[t-252:t,i])==0:
                    r[i,:] = r[:,i] = D(0)
                r[i,i] += ridge
            p = inverse(r)
            d = [v.sqrt() for v in p.diagonal()]
            w = -p/np.outer(d,d)
            np.fill_diagonal(w,D(0))
            now = np.array([D.from_float(float(v)) for v in e[t]])
            def avg(z):
                v = np.maximum(z,D(0))
                return [float(s/k) if k>tiny else 0. for s,k in zip(v@now,v.sum(1))]
            result.append(np.column_stack((avg(w),avg(-w),e[t])))
            m += a[t]-a[t-252]
            q += np.outer(a[t],a[t])-np.outer(a[t-252],a[t-252])
        return np.stack(result)
