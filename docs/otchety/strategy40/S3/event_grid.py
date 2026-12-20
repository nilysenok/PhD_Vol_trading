"""Calendar and confirmed-state rules, two independent implementations."""
import sys
import importlib
from unittest.mock import patch
import numpy as np
from states import expand
import extra,series
from panel70 import demand,o


def grid(f):
    g = extra.grid(f)
    days = f.ds.to_numpy(dtype='datetime64[D]').astype('int64')
    g['hours'] = np.repeat(days*24,9)+np.arange(len(days)*9)%9+10
    return g


def signals(g,n):
    result = {'K0':g['k'],'K1':g['k']}
    modules = [importlib.import_module(prefix+str(n)) for prefix in ('rules','peer')]
    for j in range(len(o.T)):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        args = [t,g['hours'][t]]+[g[key][t,j] for key in ('o','h','l','c','k','right')]
        first,other = (z.signals(*args) for z in modules)
        for key in first:
            for x,y in zip(first[key],other[key]):
                np.testing.assert_array_equal(x,y,err_msg=key)
        paths = [expand(g['o'][:,j],g['c'][:,j],g['k'][:,j],g['end'],z,p)
                 for z,p in ((first,False),(other,True))]
        for key,v in paths[0].items():
            np.testing.assert_array_equal(v,paths[1][key])
            result.setdefault(key,np.zeros_like(g['k']))[:,j] = v
    return result


def parts(f,g,x,w):
    out = extra.decompose(f,g,x,w)
    out.update(hours=g['hours'],valid=np.isfinite(g['o']),rights=g['right'])
    return out


if __name__=='__main__':
    with patch.object(series.r,'grid',grid),patch.object(series,'signals',signals), \
         patch.object(series,'decompose',parts):
        series.main(int(sys.argv[1]),sys.argv[2])
