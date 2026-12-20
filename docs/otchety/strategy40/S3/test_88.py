from test_79 import dummy
from reserve88 import check
import numpy as np


def test_reserve():
    f = dummy()
    f.hh = f.close.copy()
    f.seat[:] = False
    f.seat[147:168,:2] = True
    f.seat[168:,:3] = True
    n = len(f.ds)*9
    k = np.zeros((n,17),bool)
    t = 147*9
    k[t+1:t+7,2] = True
    k[t+8:,2] = True
    g = dict(k=k,c=np.repeat(f.close,9,axis=0),right=np.repeat(f.seat,9,axis=0),
             month=np.repeat(f.start,9),end=np.arange(n)%9==8,lag_index=np.ones(180),aligned=f.row.copy())
    g['c'][t+2,1] = np.nan
    spare,out = check(f,g)
    assert spare[t,2] and not spare[168*9:].any()
    assert not out['B'][t+1,2] and out['B'][t+8,2]
    assert out['C'][t+1,2]
