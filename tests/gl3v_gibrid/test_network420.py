import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug420_422 import build,weights


def test_sign():
    v = np.random.default_rng(42).normal(size=(1,252,17))
    v[:,:,0] = .1
    v[:,:,2] = -v[:,:,1]
    for n in (420,421,422):
        w = weights(v,n,1)[0]
        np.testing.assert_array_equal(w.diagonal(),0.)
        np.testing.assert_array_equal(w[0],0.)
        if n!=422:
            assert w[1,2]<-.8


def test_lag():
    v = np.random.default_rng(3).normal(size=(1,252,17))
    v[:,22:,0] = v[:,:-22,1]
    w = weights(v,422,22)[0]
    assert w[0,1]>.99 and w[1,0]<.5


def test_dates():
    v = pd.DataFrame(np.exp(np.random.default_rng(45).normal(size=(300,17))),
                     index=pd.date_range('2014-01-01',periods=300))
    v.iloc[1,3] = 0
    for n in (420,421,422):
        b = build(v,n,1)[0]
        assert len(b)==25
        z = v.copy()
        z.iloc[280:,0] *= 3
        pd.testing.assert_frame_equal(b.iloc[:5],build(z,n,1)[0].iloc[:5])
        z.iloc[275,0] *= 3
        u = build(z,n,1)[0]
        assert b.iloc[0,2]!=u.iloc[0,2]


def test_inverse421():
    from models_v2.gl3v.gibrid.precision421 import inverse,D,localcontext
    with localcontext() as ctx:
        ctx.prec = 50
        a = np.full((17,17),D('0.9'))
        np.fill_diagonal(a,D(1))
        err = a@inverse(a)-np.eye(17,dtype=int)
        assert np.max(abs(err))<D('1e-45')
