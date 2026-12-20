from test_series import compare,example
import numpy as np


def test_range():
    d = example(220)
    f = compare(74,d)
    assert len({f[k].tobytes() for k in 'ABC'})==3
    for k,v in compare(74,[x[:-360] for x in d]).items():
        np.testing.assert_array_equal(v,f[k][:-360])


def test_floor():
    n = 180
    c = np.full(n,9.)
    l = c.copy()
    l[51],l[58] = 4.,6.
    c[60],c[61] = 10.,5.
    l[61] = 5.
    b = compare(74,(c,c,l,c,np.arange(n)%9==8))['B']
    assert np.flatnonzero(b).tolist()==[60]
