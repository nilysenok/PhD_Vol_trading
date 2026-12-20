import numpy as np
from test_79 import dummy
from size_run import measured


def test_factor():
    f = dummy()
    f.seat[:,3:] = False
    market = 100+np.random.default_rng(42).uniform(-4,4,len(f.ds))
    f.close[:,:3] = market[:,None]
    g = dict(lag_index=np.roll(market,1),aligned=np.ones(len(f.ds),bool))
    x = measured(90,f,g)
    assert np.isclose(x['A'][-1,0],.5)
    assert x['B'][-1,0]==1
    f.close[-1,1] = 200
    f.close[:,:3] = f.close[:,[2,0,1]]
    y = measured(90,f,g)
    for k in x:
        np.testing.assert_allclose(x[k][:,[2,0,1]],y[k][:,:3])
    f.fresh[-2,1] = False
    assert measured(90,f,g)['A'][-1,0]==1
