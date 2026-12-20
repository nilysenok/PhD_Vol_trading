from unittest.mock import patch
import sys
import numpy as np
import event_grid
from event_grid import extra,series,o
import rules107,peer107,order_gate

base = series.r.book


def signals(g,n):
    result = {'K0':g['k'],'K1':g['k']}
    for j in range(len(o.T)):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        args = [t,g['hours'][t]]+[g[key][t,j] for key in ('o','h','l','c','k','right')]
        a,b = (m.signals(*args) for m in (rules107,peer107))
        ix = np.searchsorted(t,np.arange(len(g['k'])),side='right')
        for k,r in a.items():
            np.testing.assert_array_equal(r,b[k])
            result.setdefault(k,np.zeros_like(g['k']))[:,j] = np.r_[False,r][ix]
    return result


def book(f,g,signal,key,delays):
    if key!='A':
        return base(f,g,signal,key,delays)
    one,two = order_gate.restrict(g['k'])
    with one,two:
        w,x,d = base(f,g,signal,key,delays)
    assert not ((x['orders']>0)&~g['k']).any()
    return w,x,d


if __name__=='__main__':
    with patch.object(series.r,'grid',event_grid.grid),patch.object(series,'signals',signals), \
         patch.object(series,'decompose',event_grid.parts),patch.object(series.r,'book',book):
        series.main(int(sys.argv[1]),sys.argv[2])
