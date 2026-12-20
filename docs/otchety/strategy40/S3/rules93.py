import numpy as np


def plan(f,g):
    a,b,c = np.ones((3,*f.close.shape))
    m,valid = g['lag_index'],g['aligned']
    for i in range(39,len(m)):
        x = m[i-39:i+1]
        if valid[i-39:i+1].all() and x[-20:].min()<x[:20].min() and x[-20:].max()<x[:20].max():
            a[i] = .5
        if i<64:
            continue
        j = np.flatnonzero(f.fresh[i-64:i].all(0))
        ret = np.diff(np.log(f.close[i-64:i,j]),axis=0)
        if valid[i-63:i+1].all():
            market = np.diff(np.log(m[i-63:i+1]))
            if np.ptp(market)>1e-14:
                d = market-market.mean()
                beta = (ret*d[:,None]).sum(0)/(d*d).sum()
                b[i,j[ret.sum(0)<=beta*market.sum()+1e-12]] = .5
        keep = (np.ptp(ret[:42],0)>1e-14)&(np.ptp(ret[42:],0)>1e-14)
        if keep.sum()>=10:
            def rho(r):
                return np.corrcoef(r[:,keep].T)[np.triu_indices(keep.sum(),1)].mean()
            if rho(ret[42:])-rho(ret[:42])>.1:
                c[i] = 0
    return {'A':a,'B':b},{'C':c.astype(bool)}
