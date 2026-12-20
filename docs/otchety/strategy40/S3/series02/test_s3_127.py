import numpy as np
import pytest


def sample():
    from test_s3_126 import tape
    g = tape(270)
    g['right'][:216] = False
    g['k'] = g['right'].copy()
    g['v'][:,:] = 500000
    return g


def compare(g):
    import s3fraction,rules127,peer127
    a = rules127.features(g)
    for k,b in peer127.features(g).items():
        np.testing.assert_array_equal(a[k],b)
    g.update(a)
    out = {}
    for key,t in rules127.plan(g).items():
        np.testing.assert_array_equal(t,peer127.plan(g)[key])
        for delays in ((2,2),(1,1)):
            x,w = rules127.execute(g,key,delays,t)
            y,v = peer127.execute(g,key,delays,t)
            np.testing.assert_array_equal(w,v)
            for k in x:
                np.testing.assert_array_equal(x[k],y[k])
            out[key] = w
    return out


def test_freq():
    g = sample()
    g['v'][:216:9,0] /= 2
    g['k'][223,0] = False
    g['v'][221,1] = 100
    out = compare(g)
    assert not out['C'][218,0] and out['C'][226,0] and out['C'][218,1]
    g['v'][218:,1] = 1
    new = compare(g)
    assert out['B'][218,1]==new['B'][218,1]==1
    assert g['freq'][227,1]==.05
    g['right'][100,0] = True
    with pytest.raises(ValueError):
        compare(g)


def test_lost():
    g = sample()
    g['c'][217,0] = 91
    g['v'][217,0] = 100000
    g['v'][:216:9,1] = 1000
    g['v'][2:216:9,0] = 100
    out = compare(g)
    assert out['A'][224,0]==.5 and out['J'][220,0]==1
    assert out['B'][218,0]==.25
    assert out['C'][218,1]==0
