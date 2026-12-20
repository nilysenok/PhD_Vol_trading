"""Signal changes inside a fixed 131 episode. Reconcile all reference purchases."""
from unittest.mock import patch
import sys
import numpy as np
import extra
import series
from states import expand
from panel70 import demand


def signals(g,n):
    modules = [series.importlib.import_module(p+str(n)) for p in ('rules','peer')]
    data = {'K0':g['k'],'K1':g['k']}
    for j in range(17):
        t = np.flatnonzero(np.isfinite(g['c'][:,j]))
        params = [g[k][t,j] for k in ('o','h','l','c','k')] + [g['end'][t]]
        x,y = (mod.signals(*params) for mod in modules)
        demand(set(x)==set(y) and set('ABC')<=set(x),'keys')
        for k in x:
            for a,b in zip(x[k],y[k]):
                np.testing.assert_array_equal(a,b,err_msg=f'{n}{k}/{j}')
        a,b = (expand(g['o'][:,j],g['c'][:,j],g['k'][:,j],g['end'],
                      {k:(t,*v) for k,v in z.items()},peer) for z,peer in ((x,False),(y,True)))
        for k in a:
            demand(np.array_equal(a[k],b[k]),f'{k} state {j}')
            data.setdefault(k,np.zeros_like(g['k']))[:,j] = a[k]
    return data


def trades(g,x):
    rows = []
    for j in range(x['held'].shape[1]):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        fills = x['fills'][t,j]
        o,c,d = [g[name][t,j] for name in ('o','c','div')]
        a,b = np.flatnonzero(fills>0),np.flatnonzero(fills<0)
        for i,k in enumerate(a):
            edge = i>=len(b)
            last = len(t)-1 if edge else b[i]
            mark = c[-1] if edge else o[last]
            payout = np.log1p(d[k+1:last+1]/o[k+1:last+1]).sum()
            net = np.log(mark/o[k])+payout-(.0005 if edge else .001)
            rows.append((j,t[k],len(g['o']) if edge else t[last],net*100/3,int(edge)))
    return np.array(rows).reshape(-1,5)


def decompose(f,g,x,w):
    out = extra.decompose(f,g,x,w)
    out['trades'] = trades(g,x)
    demand(abs(out['trades'][:,3].sum()-100*(w.G-w.C).sum()/17)<1e-8,'episode total')
    return out


if __name__=='__main__':
    with patch.object(series.r,'grid',extra.grid),patch.object(series,'signals',signals), \
         patch.object(series,'decompose',decompose):
        series.main(int(sys.argv[1]),sys.argv[2])
