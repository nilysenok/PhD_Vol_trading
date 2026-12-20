from test_79 import dummy
from gated import measured
import numpy as np
import peer94,rules94


def test_pivots():
    x = np.arange(40.)+100
    x[24] = 90
    x[34] = 95
    for func in [peer94.stable,rules94.stable]:
        assert func(x) and not func(x[:-1])
    x[35] = 95
    assert not rules94.stable(x) and not peer94.stable(x)


def test_market():
    f = dummy()
    f.close[:,0:11] *= -1
    rng = np.random.default_rng(42)
    o = rng.uniform(1,2,(1620,17))
    o[99:103,2] = np.nan
    g = dict(lag_index=np.cumsum(rng.normal(size=180))+100,aligned=np.ones(180,bool),
             c=o,h=o,o=o,k=np.ones_like(o,bool))
    g['aligned'][120] = False
    _,gate = measured(94,f,g)
    g['lag_index'][150:] = 102
    _,b = measured(94,f,g)
    for k,a in gate.items():
        assert (~a).any() and a[120*9].all()
        np.testing.assert_array_equal(a[:150*9],b[k][:150*9])


def test_gap_in_unstable_regime():
    f = dummy()
    p = np.ones((1620,17))
    p[901,0] = np.nan
    g = dict(lag_index=np.arange(180.)+100,aligned=np.ones(180,bool),
             c=p,h=p,o=p,k=np.ones_like(p,bool))
    _,b = measured(94,f,g)
    assert not b['A'][901,0]
