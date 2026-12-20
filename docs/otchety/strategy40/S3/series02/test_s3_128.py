import numpy as np


def observed(g):
    import s3fraction,rules128,peer128
    out = {}
    d = peer128.plan(g)
    for k,t in rules128.plan(g).items():
        np.testing.assert_array_equal(t,d[k])
        for delay in ((2,2),(1,1)):
            x,w = rules128.execute(g,k,delay,t)
            y,v = peer128.execute(g,k,delay,t)
            for label in x:
                np.testing.assert_array_equal(x[label],y[label])
            np.testing.assert_array_equal(w,v)
            out[k] = w
    return d,out


def test_initial():
    from test_s3_126 import tape
    g = tape(270)
    mask = g['month']%2==1
    g['right'][:,0] = mask
    g['k'][:,0] = mask
    g['o'][27::54,0] = 102
    g['c'][190,0] = 101
    g['k'][20:30,1:] = True
    g['o'][20,1:] = 102
    g['c'][20,1] = 102
    d,w = observed(g)
    assert d['A'][135,0] and not d['A'][189,0] and d['A'][190,0]
    assert not d['B'][20,1] and d['B'][21,1] and d['B'][20,2]
    g['o'][27,0] = g['c'][27,0] = np.nan
    assert observed(g)[0]['A'][189,0]


def test_fifth():
    from test_s3_126 import tape
    g = tape(270)
    g['k'] = g['right'] & ((np.arange(270)[:,None]%18)<9)
    _,old = observed(g)
    g['o'][110,0] *= 1.1
    _,new = observed(g)
    assert new['J'][111,0]==1 and new['C'][111,0]==.5
    assert new['C'][110,0]==.5
    np.testing.assert_array_equal(old['C'][:111],new['C'][:111])
