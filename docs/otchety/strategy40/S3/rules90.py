import numpy as np


def size(f,g):
    out = np.ones((3,len(f.ds),17))
    for d in np.flatnonzero(f.row&(f.seat.sum(1)==3)):
        members = np.where(f.seat[d])[0]
        if d<64 or not g['aligned'][d-63:d+1].all() or not f.fresh[d-64:d,members].all():
            continue
        prices = f.close[d-64:d][:,members]
        returns = np.diff(np.log(prices),axis=0)
        x = np.diff(np.log(g['lag_index'][d-63:d+1]))
        x -= x.mean()
        if (x*x).sum()<=1e-12:
            continue
        y = returns-returns.mean(axis=0)
        beta = (x[:,None]*y).sum(0)/(x*x).sum()
        resid = y[-1]-x[-1]*beta
        for r,j in enumerate(members):
            others = np.delete(np.arange(3),r)
            if not f.on[d-1,members[others]].all():
                continue
            if beta.min()>1e-12:
                r2 = (beta[r]**2)*(x*x).sum()/(y[:,r]**2).sum()
                out[0,d,j] = 1-.5*min(r2,1.)
            if min(resid[others]) < -1e-12 and max(resid[others])>1e-12:
                out[1,d,j] = .5
            if prices[-5:,r].min()<=prices[-10:-5,r].min():
                worst = np.argsort(returns[:,others].sum(1),kind='stable')[:7]
                if (returns[worst,r]<0).sum()>=5:
                    out[2,d,j] = .5
    return dict(zip('ABC',out))
