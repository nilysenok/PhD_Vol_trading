import numpy as np
from test_series import compare,example
import rules72


def test_clock():
    d = example(140)
    d[3][:] = 100+5*(d[3]-100)
    x = compare(72,d)
    y = compare(72,tuple(v[:-360] for v in d))
    assert len({x[k].tobytes() for k in 'ABC'})==3
    for k in y:
        np.testing.assert_array_equal(x[k][:-360],y[k])


def test_reversal():
    data = example(10)
    p = data[3]
    p[:] = 1.
    flat = compare(72,data)
    assert not any(flat[k].any() for k in ('A','B','C','A2','B2','C2'))
    p[-6:] = np.exp([.03,.005,.04,.01,.025,.04])
    x = compare(72,data)
    assert not x['C'][:-1].any() and x['C'][-1]
    assert rules72.signals(*data)['C'][0][-1]==89


def test_boundary():
    data = example(10)
    data[3][:] = 1.
    data[3][-3:] = np.exp([.01999,.02,.02001])
    when = rules72.signals(*data)['C'][0]
    # The crossing is decided by the actual log price in machine precision.
    assert when[0]==np.flatnonzero(np.log(data[3])>=.02)[0]
