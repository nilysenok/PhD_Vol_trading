import numpy as np


def compare(g):
    import s3fraction,rules135,peer135
    out = {}
    for key,v in rules135.plan(g).items():
        np.testing.assert_array_equal(v,peer135.plan(g)[key])
        for delays in ((2,2),(1,1)):
            x,w = rules135.execute(g,key,delays,v)
            y,z = peer135.execute(g,key,delays,v)
            for k in x:
                np.testing.assert_array_equal(x[k],y[k])
            np.testing.assert_array_equal(w,z)
            out[key] = w
    return out


def test_sales():
    from test_s3_126 import tape
    g = tape(72)
    g['c'][11:,0] = 103
    g['k'][20:30,0] = True
    g['c'][12,1] = 97
    g['div'][18,2] = 1.
    g['k'][22:40,2] = True
    g['c'][25,2] = 102
    g['o'][27:29,2] = g['c'][27:29,2] = np.nan
    w = compare(g)
    assert w['H'][18,0]==0 and w['B'][18,0]==.5
    assert w['B'][12,0]==1 and w['B'][13,0]==.5
    assert w['C'][14,1]==.5 and w['J'][14,1]==1
    assert w['A'][28,2]==1 and w['A'][29,2]==.5


def test_prefix():
    from test_s3_116 import tape
    g,_ = tape(66)
    d = compare(g)
    shortened = compare({k:v[:366] for k,v in g.items()})
    for k in d:
        np.testing.assert_array_equal(shortened[k],d[k][:366])
