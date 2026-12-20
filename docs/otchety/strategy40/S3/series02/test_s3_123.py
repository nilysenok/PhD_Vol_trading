import numpy as np


def tape():
    from test_s3_116 import tape as source
    g,f = source(70)
    f.seat = np.zeros_like(f.fresh)
    for d in np.flatnonzero(f.row):
        f.seat[d,[0,1,2+(d//5)%2]] = True
    g['right'] = np.repeat(f.seat,9,axis=0)
    g['k'][:] = True
    f.passed = f.fresh.copy()
    f.close[:,2:4] = 100
    f.close[10,2] = 102
    return g,f


def compare(g,f):
    from pairs123 import check
    import rules123,peer123
    stats = [m.measures(g,f) for m in (rules123,peer123)]
    for x,y in zip(*stats):
        np.testing.assert_array_equal(x,y)
    return stats


def test_repeated():
    g,f = tape()
    stats = compare(g,f)
    assert stats[0][0][15,2,3,1]
    assert stats[0][1][20,3,2,2]
    g['o'][9*15:9*15+4,2] = np.nan
    from pairs123 import check
    import rules123,peer123
    for name in 'ABCF':
        check(name,g,(rules123,peer123),stats,(1,1))


def test_prefix():
    from types import SimpleNamespace
    g,f = tape()
    a = compare(g,f)[0]
    b = compare({k:v[:315] for k,v in g.items()},SimpleNamespace(**{k:v[:35] for k,v in vars(f).items()}))[0]
    for x,y in zip(a,b):
        np.testing.assert_array_equal(x[:35],y)
