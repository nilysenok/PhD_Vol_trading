import numpy as np
from test_series import compare,example
import rules75


def test_hours():
    data = example(140)
    rules = rules75.signals(*data)
    assert len(rules['A'][0])+1==len(rules['A2'][0])
    assert np.all(rules['A'][0]%9==8)
    assert not np.any(rules['B2'][0]%9==8)
    f = compare(75,data)
    assert len({f[k].tobytes() for k in 'ABC'})==3
    for k,v in compare(75,[x[:-360] for x in data]).items():
        np.testing.assert_array_equal(v,f[k][:-360])


def test_lagged_scale():
    o,h,l,c,end = example()
    o[:180] = c[:180]
    assert rules75.signals(o,h,l,c,end)['B'][0][0]>=233
