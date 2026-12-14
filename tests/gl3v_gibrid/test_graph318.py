import numpy as np
from models_v2.gl3v.gibrid.krug318_320 import exposure


def test_past_and_direction():
    x = np.random.default_rng(42).integers(0,2,(537,7))
    for n in (318,319,320):
        e = exposure(x,n)
        for t in (0,1,7,251,252,253,254,504,505,536):
            lag = int(n!=318)
            def conn(offset):
                b = max(t-offset,lag)
                a = max(lag,b-252)
                y,z = x[a:b],x[a-lag:b-lag]
                pos = (1+y.T@z)/(2+z.sum(axis=0))
                neg = (1+y.T@(1-z))/(2+(1-z).sum(axis=0))
                w = (pos-neg).clip(min=0)
                np.fill_diagonal(w,0)
                return w
            w = conn(0)
            if n==320:
                w = np.minimum(w,conn(252))
            expected = (w@x[t])/np.where(w.sum(axis=1)>0,w.sum(axis=1),1)
            np.testing.assert_allclose(e[t],expected,atol=1.e-13)
        np.testing.assert_array_equal(e[:99],exposure(x[:99],n))


def test_equal_boundary():
    x = np.array([[0,0,0],[1,1,1],[0,0,1]])
    assert exposure(x,318)[2,0]==.5
