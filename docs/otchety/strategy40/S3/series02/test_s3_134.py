import numpy as np


def examine(g):
    import s3fraction,rules134,peer134
    out = {}
    for key,v in rules134.plan(g).items():
        np.testing.assert_array_equal(v,peer134.plan(g)[key])
        for delays in ((2,2),(1,1)):
            x,w = rules134.execute(g,key,delays,v)
            y,z = peer134.execute(g,key,delays,v)
            for k in x:
                np.testing.assert_array_equal(x[k],y[k])
            np.testing.assert_array_equal(w,z)
            out[key] = w
    return out


def test_recover():
    from test_s3_126 import tape
    g = tape(72)
    g['k'] = g['right'].copy()
    g['c'][11:16,0] = [99,98,97,96,101]
    g['c'][26,0] = 101
    g['div'][11,1] = 20
    g['div'][13,1] = 2
    g['o'][13,2] = g['c'][13,2] = np.nan
    w = examine(g)
    assert w['A'][13,0]==.5 and w['B'][17,0]==1
    assert w['C'][26,0]==.5 and w['C'][27,0]==.5
    g['month'][:] = 0
    assert examine(g)['C'][27,0]==1
    assert w['A'][13,1]==.5 and w['A'][15,1]==1
    assert w['A'][13,2]==1 and w['A'][14,2]==.5 and w['A'][-1,2]==.5


def test_prefix():
    from test_s3_116 import tape
    g,_ = tape(66)
    d = examine(g)
    shortened = examine({k:v[:366] for k,v in g.items()})
    for k in d:
        np.testing.assert_array_equal(shortened[k],d[k][:366])
