from test_series import compare,example
import numpy as np


def test_scales():
    data = example(250)
    data[1][:] = data[3] + .02
    full = compare(73,data)
    short = compare(73,[x[:-360] for x in data])
    assert len({full[k].tobytes() for k in 'ABC'})==3
    for key in short:
        np.testing.assert_array_equal(full[key][:-360],short[key])


def test_constant_and_rising():
    o,h,l,c,end = example()
    for jump in (0,.1):
        p = 100+jump*np.arange(len(c))
        out = compare(73,(p,p,p,p,end))
        assert not out['C'].any()
        for key in ('A','B'):
            assert not out[key][:135].any()
            assert (out[key][135:]==bool(jump)).all()
