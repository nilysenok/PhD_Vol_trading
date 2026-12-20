import numpy as np
import rules108,peer108


def both(k,c,live):
    n = len(c)
    cal = np.arange(n)
    args = cal,k,c,np.zeros(n),cal//10,live
    a,b = (m.score(*args) for m in (rules108,peer108))
    np.testing.assert_allclose(a,b,equal_nan=True,atol=1e-12,rtol=0)
    return np.array(a)


def test_partial():
    c = 1.+np.arange(30)
    k = np.arange(30)%5>0
    k[-5:] = True
    live = np.ones(30,bool)
    a = both(k,c,live)
    assert a[0]>0 and np.isnan(a[1:]).all()
    c[-1] = 10000.
    np.testing.assert_array_equal(a,both(k,c,live))
    k[-5:-1] = False
    b = both(k,c,live)
    assert b[1]==1 and b[2]>0
    live[:22] = False
    assert np.isnan(both(k,c,live)).all()


def test_sparse():
    rng = np.random.default_rng(108)
    for i in range(50):
        k = rng.random(160)>.3
        both(k,rng.uniform(1,1.1,len(k)),np.arange(160)>40)
