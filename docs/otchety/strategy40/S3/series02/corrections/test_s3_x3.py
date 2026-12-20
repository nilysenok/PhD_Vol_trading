import numpy as np
from test_s3_corrections import compare,prefix,folders


def tape():
    from test_s3_145 import case
    g = case()
    g['l'] = np.minimum(g['c'],g['o'])
    return g


def test_first_change():
    g = tape()
    v = prefix(g,3,36)
    assert v['A']['fills'][29,3]>0 and v['A']['held'][37,1]
    assert v['A']['fills'][38,1]<0
    g['o'][29:36,3:6] = g['c'][29:36,3:6] = np.nan
    w = compare(g,3)
    assert w['A']['held'][38,1]


def test_other_price():
    g = tape()
    g['c'][29:36,3] = 90
    g['c'][30,1] = 89
    g['c'][37,1] = 85
    v = prefix(g,3,45)
    assert v['B']['held'][38,1] and not v['B']['held'][39,1]
    g['c'][36:45,3] = 125
    w = compare(g,3)
    np.testing.assert_array_equal(v['B']['orders'][:45,1],w['B']['orders'][:45,1])
    g['c'][35,3] = 105
    y = compare(g,3)
    assert y['B']['held'][39,1]


def test_contest():
    g = tape()
    g['c'][28:,3] = 102
    v = prefix(g,3,36)
    assert v['C']['held'][37,0] and not v['C']['held'][38,0]
    g['c'][27:35,3] = 75
    w = compare(g,3)
    np.testing.assert_array_equal(v['C']['orders'][:36,0],w['C']['orders'][:36,0])


def test_incomplete():
    g = tape()
    rng = np.random.default_rng(745)
    g['o'][rng.random(g['o'].shape)<.05] = np.nan
    g['c'] = g['o']+rng.normal(size=g['o'].shape)
    g['l'] = np.minimum(g['c'],g['o'])
    prefix(g,3,45)
