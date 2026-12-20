import numpy as np
from test_85 import tape
from turn86 import check,rules86,peer86
from test_79 import dummy


def test_delay():
    g,_ = tape()
    stats = np.ones((6,17,6))
    stats[2,3] = [2,1,1,2,2,2]
    g['o'][18:21,0] = np.nan
    for key in 'ABC':
        x = check(key,g,(rules86,peer86),[stats]*2,(1,1))
        assert x[4][18,3]==0
        assert np.where(x[2][:,3]>0)[0].tolist()==([] if key=='B' else [23])


def test_features():
    f = dummy()
    f.close += np.random.default_rng(42).normal(size=f.close.shape)
    a,b = (m.measures(None,f) for m in (rules86,peer86))
    np.testing.assert_allclose(a,b,rtol=0,atol=1.1e-10)


def test_cash():
    from cycles86 import alternative
    from phase import trades
    g,_ = tape()
    g['c'] = g['o']
    g['div'] = np.zeros_like(g['o'])
    stats = np.ones((6,17,6))
    stats[2,3] = [2,1,1,2,2,2]
    x = check('A',g,(rules86,peer86),[stats]*2,(1,1))
    orders = dict(held=x[2].cumsum(0).astype(bool),fills=x[2])
    z = alternative(g,orders,x[4],trades(g,orders),'A')
    assert z['cycles'][0,6]<0
