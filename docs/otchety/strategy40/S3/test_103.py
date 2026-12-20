from test_95 import sample
import numpy as np
from gated import measured


def test_delay():
    f,g = sample()
    g['c'][:,0] = np.arange(len(g['c']))+1
    x,a = measured(103,f,g)
    assert a['C'][45,0] and not a['C'][44,0]
    assert a['A'][10,0] and not a['A2'][9,0]
    assert a['B'][18,0] and not a['B2'][17,0]
    g['c'][54:] += 1e4
    _,b = measured(103,f,g)
    for k in 'ABC':
        assert not (a[k]&~a[k+'2']).any() and (a[k]!=a[k+'2']).any()
        np.testing.assert_array_equal(a[k][:54],b[k][:54])
    np.testing.assert_array_equal(a['C'][:63],b['C'][:63])
