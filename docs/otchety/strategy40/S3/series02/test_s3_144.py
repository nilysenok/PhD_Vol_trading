from test_s3_126 import tape
import numpy as np


def compare(g):
    import s3fraction,rules144,peer144
    g.update(rules144.features(g))
    for k,v in peer144.features(g).items():
        np.testing.assert_array_equal(g[k],v)
    ans = {}
    for key,target in rules144.plan(g).items():
        for d in ((1,2),(2,1),(2,2),(1,1)):
            a,w = rules144.execute(g,key,d,target)
            b,v = peer144.execute(g,key,d,target)
            for k in a:
                np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(w,v)
            ans[key] = w
    return ans


def case():
    g = tape()
    g['k'] = g['right'].copy()
    g['k'][:16,2] = False
    g['c'][16,0] = 90
    return g


def test_revoke():
    g = case()
    g['k'][17:,2] = False
    w = compare(g)
    assert w['C'][18,0]==1 and w['A'][18,0]==0 and w['B'][18,0]==.5
    g['c'][17,0] = 90
    assert compare(g)['C'][18,0]==0


def test_release():
    g = case()
    w = compare(g)
    assert w['B'][18,0]==.5 and w['B'][20,0]==0 and w['G'][20,0]==.5
    g['o'][18,2] = g['c'][18,2] = np.nan
    assert compare(g)['B'][20,0]==.5


def test_many():
    rng = np.random.default_rng(144)
    g = tape(450)
    g['k'] = rng.random(g['o'].shape)>.2
    g['o'][rng.random(g['o'].shape)<.05] = np.nan
    g['c'] = g['o']+rng.normal(size=g['o'].shape)
    compare(g)
