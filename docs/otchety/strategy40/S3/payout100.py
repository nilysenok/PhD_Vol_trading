"""Restrict a signal to validated announcements. Leave the accounting untouched."""
import sys
import numpy as np
from unittest.mock import patch
from states import expand
import rules100,peer100
import extra,series
from panel70 import c,demand,DEST,o


def grid(f):
    g = extra.grid(f)
    table = c.dv.read_svod('razrabotka',DEST.parent/'references/s3_events.csv')
    cal = f.m.cal['D']
    np.testing.assert_array_equal(cal,f.ds.to_numpy(dtype='datetime64[D]'))
    valid = np.isfinite(g['o']).reshape(len(cal),9,17)
    args = table,cal,valid.any(1),o.T,c.dv.DIV_NALOG
    cash = rules100.calendar(*args)
    np.testing.assert_allclose(cash,peer100.calendar(*args),rtol=0,atol=1e-12)
    d,j = np.where(cash[0]>0)
    t = d*9+valid[d,:,j].argmax(1)
    raw = np.zeros_like(g['o'])
    raw[t,j] = cash[0,d,j]
    np.testing.assert_allclose(raw,g['div'],rtol=0,atol=1e-12)
    g['known'] = np.zeros_like(raw)
    g['known'][t,j] = cash[1,d,j]
    demand((g['known']<=raw+1e-12).all(),'paid')
    return g


def signals(g,n):
    result = {'K0':g['k'],'K1':g['k']}
    for j in range(len(o.T)):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        args = [t]+[g[key][t,j] for key in ('o','h','l','c','k','known')]
        first,other = (z.signals(*args) for z in (rules100,peer100))
        for key in first:
            for x,y in zip(first[key],other[key]):
                np.testing.assert_array_equal(x,y,err_msg=key)
        paths = [expand(g['o'][:,j],g['c'][:,j],g['k'][:,j],g['end'],z,p)
                 for z,p in ((first,False),(other,True))]
        for key,v in paths[0].items():
            np.testing.assert_array_equal(v,paths[1][key])
            result.setdefault(key,np.zeros_like(g['k']))[:,j] = v
    np.testing.assert_array_equal(result['C2'],result['K1'])
    return result


def parts(f,g,x,w):
    out = extra.decompose(f,g,x,w)
    if 'known' in g:
        out.update(paid_all=g['div'].reshape(-1,9,17).sum(1),
                   paid_known=g['known'].reshape(-1,9,17).sum(1))
    return out


if __name__=='__main__':
    with patch.object(series.r,'grid',grid),patch.object(series,'signals',signals), \
         patch.object(series,'decompose',parts):
        series.main(int(sys.argv[1]),sys.argv[2])
