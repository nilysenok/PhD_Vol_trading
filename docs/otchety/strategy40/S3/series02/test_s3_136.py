import numpy as np


def compare(g):
    import s3fraction,rules136,peer136
    books = {}
    for key,v in rules136.plan(g).items():
        np.testing.assert_array_equal(v,peer136.plan(g)[key])
        for delays in ((2,2),(1,1)):
            x,w = rules136.execute(g,key,delays,v)
            y,z = peer136.execute(g,key,delays,v)
            for k in x:
                np.testing.assert_array_equal(x[k],y[k])
            np.testing.assert_array_equal(w,z)
            books[key] = w
    return books


def test_decisions():
    from test_s3_126 import tape
    g = tape(108)
    g['k'] = g['right'].copy()
    g['c'][11,0] = 102
    g['c'][11:20,1] = 101
    g['c'][20:25,1] = 101
    g['c'][29:32,1] = 101
    g['k'][50:60,0] = False
    g['k'][44:,2] = False
    g['c'][14:,2] = 102
    w = compare(g)
    assert w['A'][29,0] and not w['A'][30:60,0].any() and w['A'][62,0]
    assert w['B'][38,1]==1 and w['B'][39,1]==.5
    assert w['C'][60,2] and not w['J'][60,2]
    g['right'][54:,2] = False
    assert not compare(g)['C'][54,2]


def test_short():
    from test_s3_116 import tape
    g,_ = tape(75)
    d = compare(g)
    shortened = compare({k:v[:366] for k,v in g.items()})
    for k in d:
        np.testing.assert_array_equal(shortened[k],d[k][:366])
