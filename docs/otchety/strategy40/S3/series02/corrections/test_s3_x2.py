import numpy as np
from test_s3_corrections import compare,prefix,folders


def panel():
    from test_s3_126 import tape
    g = tape(108)
    g['month'] = np.arange(108)//54
    g['k'] = g['right'].copy()
    g['k'][:15,2] = False
    g["k"][:,1] = False
    g['c'][21,0] = 90
    return g


def test_lagged_action():
    g = panel()
    x = prefix(g,2,27)
    assert x['A']['fills'][23,0]<0 and x['B']['fills'][29,0]<0
    g['c'][18:27,2] = 85
    y = compare(g,2)
    assert y['B']['fills'][29,0]==0
    for key in 'ABC':
        np.testing.assert_array_equal(x[key]['orders'][:27,0],y[key]['orders'][:27,0])
    g['k'][17,2] = False
    z = compare(g,2)
    assert not z['A']['events'][21,0,0]


def test_busy():
    rng = np.random.default_rng(744)
    g = panel()
    g['k'] = rng.random(g['o'].shape)>.1
    g['c'] += rng.normal(size=g['o'].shape)
    prefix(g,2,54)
