import numpy as np
from test_79 import dummy
from size_run import measured
import money


def test_size_lag():
    f = dummy()
    f.close += np.random.default_rng(42).normal(size=f.close.shape)
    f.fresh[119,0] = False
    x = measured(89,f,None)
    f.close[-20:] *= 2
    y = measured(89,f,None)
    for k in x:
        np.testing.assert_array_equal(x[k][:161*9],y[k][:161*9])


def test_purchase():
    orders = np.zeros((27,17),int)
    orders[7,0] = orders[8,1] = 1
    fills = np.zeros_like(orders)
    fills[9,0:2] = 1
    fills[18,0] = -1
    held = fills.cumsum(0)>0
    sizes = np.ones(held.shape)
    sizes[7] = .25
    sizes[8] = .75
    w = money.sizes(orders,fills,held,sizes,1)
    assert w[9,:2].tolist()==[.25,.75]
    p = np.ones_like(w)*10
    p[18:] = 11
    d = np.zeros_like(w)
    d[18,0] = 1
    g = dict(o=p,c=p,div=d)
    a,b = money.account(g,w),money.alternative(g,w)
    for k in a:
        np.testing.assert_allclose(a[k],b[k],rtol=0,atol=1e-12)
    _,r = money.ledger(g,w,dict(orders=orders,fills=fills))
    assert abs(r['total_pp']-100*(a['G']-a['C']).sum()/17)<1e-10
    assert np.isclose(a['G'][2,0],.25*17/3*np.log(1.2))
