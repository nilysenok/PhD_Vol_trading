"""Supply already pinned inputs to newer rules and decompose the actual holding path."""
from unittest.mock import patch
import sys
import numpy as np
import series
from states import expand
from panel70 import demand

base_grid = series.r.grid
base_decompose = series.decompose


def grid(f):
    g = base_grid(f)
    dates,values = f.m.ref['idx']
    days = f.ds.to_numpy(dtype='datetime64[D]')
    demand(np.all(dates[1:]>dates[:-1]) and dates.max()<=np.datetime64('2021-12-30'),'idx dates')
    p = np.searchsorted(dates,days,side='left')-1
    prev = np.full(len(days),np.nan)
    prev[p>=0] = values[p[p>=0]]
    exact = np.zeros(len(days),bool)
    exact[1:] = (p[1:]>=0)&(dates[p[1:]]==days[:-1])
    g.update(lag_index=prev,aligned=exact)
    return g


def signals(g,n):
    modules = [series.importlib.import_module(p+str(n)) for p in ('rules','peer')]
    data = {'K0':g['k'],'K1':g['k']}
    for j in range(len(series.o.T)):
        params = [g[k][:,j] for k in ('o','h','l','c')]+[g['end'],g['div'][:,j]]
        if n>=77:
            params += [g['lag_index'],g['aligned']]
        x,y = (mod.signals(*params) for mod in modules)
        demand(set(x)==set(y) and set('ABC')<=set(x),'keys')
        for k in x:
            for a,b in zip(x[k],y[k]):
                demand(np.array_equal(a,b),f'{k} predicate {j}, {np.flatnonzero(a!=b)[:5]}')
        a,b = (expand(params[0],params[3],g['k'][:,j],g['end'],z,peer) for z,peer in ((x,False),(y,True)))
        for k in a:
            demand(np.array_equal(a[k],b[k]),f'{k} state {j}')
            if not j:
                data[k] = np.zeros_like(g['k'])
            data[k][:,j] = a[k]
    return data


def parts(g,held):
    o,c = g['o'],g['c']
    night = np.zeros_like(o)
    intra = np.zeros_like(o)
    for j in range(o.shape[1]):
        t = np.flatnonzero(np.isfinite(o[:,j]))
        carried = held[t[:-1],j]/3
        gap = np.log(o[t[1:],j]/c[t[:-1],j])*carried
        same = t[1:]//9==t[:-1]//9
        night[t[1:],j] = gap*(~same)
        intra[t[1:],j] = gap*same
        intra[t,j] += np.log(c[t,j]/o[t,j])*held[t,j]/3
    return (v.reshape(-1,9,o.shape[1]).sum((1,2)) for v in (night,intra))


def decompose(f,g,x,w):
    out = base_decompose(f,g,x,w)
    night,intra = parts(g,x['held'])
    out.update(night=night[f.row],intra=intra[f.row],aligned=g['aligned'][f.row])
    np.testing.assert_allclose(out['gross'],out['night']+out['intra']+out['payout'],atol=1e-12,rtol=0)
    return out


if __name__=='__main__':
    with patch.object(series.r,'grid',grid),patch.object(series,'signals',signals), \
         patch.object(series,'decompose',decompose):
        series.main(int(sys.argv[1]),sys.argv[2])
