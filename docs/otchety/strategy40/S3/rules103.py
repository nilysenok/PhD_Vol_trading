import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win


def core(c):
    out = {k:np.zeros(len(c),bool) for k in ('A','A2','B','B2','C','C2')}
    t = np.flatnonzero(np.isfinite(c))
    p = c[t]
    z = win(p,11)
    def advance(i):
        return z[:,i+9]+z[:,i+6]-z[:,i+3]-z[:,i]>2e-10
    out['A2'][t[10:]] = advance(1)
    out['A'][t[10:]] = advance(1)&advance(0)
    out['B2'][t[18:]] = p[18:]-p[:-18]>1e-10
    out['B'][t[18:]] = out['B2'][t[18:]]&(p[17:-1]-p[:-18]>1e-10)
    dates = np.where(np.isfinite(c.reshape(-1,9)).all(1))[0]
    q = win(c[dates*9+8],5)
    x = np.arange(5)
    def fit(ix):
        a = x[ix]
        return (q[:,ix]*(a-a.mean())).sum(1)>1e-10
    all_five = fit(x)
    omit = np.logical_and.reduce([fit(x!=i) for i in x])
    count = np.searchsorted(dates,t//9)
    for k,signal in [('C',all_five&omit),('C2',all_five)]:
        out[k][t[count>=5]] = signal[count[count>=5]-5]
    return out


def plan(f,g):
    result = {}
    for j,c in enumerate(g['c'].T):
        for k,r in core(c).items():
            result.setdefault(k,np.zeros_like(g['k']))[:,j] = r
    return {},result
