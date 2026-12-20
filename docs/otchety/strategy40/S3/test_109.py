import numpy as np
import pandas as pd
from test_79 import dummy
from layers109 import measured


def machine():
    f = dummy()
    f.ds = pd.bdate_range('2015-01-01',periods=180)
    rng = np.random.default_rng(42)
    f.close = np.exp(rng.normal(.003,.01,f.close.shape).cumsum(0))
    f.fresh[140,2] = False
    o = np.repeat(f.close,9,0)
    k = (np.arange(len(o))[:,None]>=np.arange(17)*14)&np.ones_like(o,bool)
    k[1215:1260,:3] = False
    o[1198,1] = np.nan
    g = dict(k=k,o=o,h=o,l=o,c=o,aligned=np.ones(len(f.ds),bool),
             lag_index=100+rng.normal(size=len(f.ds)).cumsum())
    return f,g


def test_architectures():
    f,g = machine()
    st,_,grids = measured(109,f,g)
    assert (grids['C']['right']!=grids['C2']['right']).any()
    assert (grids['B']['right']!=grids['B2']['right']).any()
    f.close[150:] *= 2
    g['lag_index'][151:] = 110
    x,_,y = measured(109,f,g)
    for k in y:
        np.testing.assert_array_equal(y[k]['right'][:151*9],grids[k]['right'][:151*9])
    np.testing.assert_array_equal(x['D'][:151*9],st['D'][:151*9])
