import numpy as np


def scenario():
    from test_s3_126 import tape
    g = tape(108)
    g['right'][27:54,0] = False
    g['right'][27:54,3] = True
    g['k'] = g['right'].copy()
    g['k'][27:54,0] = True
    g['k'][66,0] = False
    g['k'][:25,1] = False
    g['o'][27:33,0] = g['c'][27:33,0] = np.nan
    g['c'][31,3] += 1
    return g


def compare(g):
    import s3fraction,rules142,peer142
    g.update(rules142.features(g))
    np.testing.assert_array_equal(g['relative'],peer142.features(g)['relative'])
    x = {}
    for k,target in rules142.plan(g).items():
        for d in ((2,2),(1,1)):
            a,w = rules142.execute(g,k,d,target)
            b,v = peer142.execute(g,k,d,target)
            for name in a:
                np.testing.assert_array_equal(a[name],b[name])
            np.testing.assert_array_equal(w,v)
            x[k] = a
    return x


def test_capacity():
    g = scenario()
    x = compare(g)
    assert x['B']['events'][29,0,3]
    assert x['B']['held'][33,3] and not x['G']['held'][33,3]
    assert x['C']['events'][27,0,1] and not x['C']['held'][33,1]
    assert not x['A']['held'][60,0] and x['A']['held'][70,0]


def test_permission():
    g = scenario()
    g['k'][40,3] = False
    x = compare(g)
    assert x['C']['held'][42,1] and not x['J']['held'][42,1]
    g['c'][28:,3] = 100
    y = compare(g)
    assert x['B']['events'][29,0,3] and y['B']['events'][29,0,3]
    assert not y['B']['held'][35,3]
