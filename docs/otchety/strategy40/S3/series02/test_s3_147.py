from test_s3_126 import tape
import numpy as np


def panel():
    g = tape(108)
    g['k'] = g['right'].copy()
    g['k'][32:36] = False
    g['c'][11:20,:2] = 101
    g['c'][21,0] = 99
    g['c'][16,1] = 99
    g['c'][41,:3] = 98
    g['l'] = np.minimum(g['c'],g['o'])
    return g


def compare(g):
    import s3fraction,rules147,peer147
    g.update(rules147.features(g))
    for k,v in peer147.features(g).items():
        np.testing.assert_array_equal(g[k],v)
    ans = {}
    for key,target in rules147.plan(g).items():
        for d in ((1,2),(2,1),(2,2),(1,1)):
            a,w = rules147.execute(g,key,d,target)
            b,v = peer147.execute(g,key,d,target)
            for k in a:
                np.testing.assert_array_equal(a[k],b[k],err_msg=key+k)
            np.testing.assert_array_equal(a['fills'].cumsum(0),w>0)
            np.testing.assert_array_equal(w,v)
            assert w.sum(1).max()<=3 and not ((a['fills']>0)&~g['right']).any()
            ans[key] = w
    np.testing.assert_array_equal(ans['M'],.5*(ans['P']+ans['H']))
    return ans


def test_transfer():
    g = panel()
    z = compare(g)
    assert z['A'][24,0] and not z['A'][24,1]
    assert z['B'][12,0]==.5 and z['B'][13,0]==1
    assert z['C'][24,0] and not z['C'][43,0]
    g['div'][30,0] = 1
    assert compare(g)['C'][43,0]


def test_boundary():
    g = panel()
    g['o'][13,0] = g['c'][13,0] = np.nan
    w = compare(g)
    assert w['B'][25,0]==.5
    short = {k:v[:18] for k,v in g.items()}
    for key,v in compare(short).items():
        np.testing.assert_array_equal(v,w[key][:18])


def test_stress():
    rng = np.random.default_rng(147)
    g = tape(540)
    g['o'][rng.random(g['o'].shape)<.05] = np.nan
    g['c'] = g['o']+rng.normal(size=g['o'].shape)
    g['l'] = np.minimum(g['c'],g['o'])
    for t in range(1,len(g['o'])):
        g['k'][t] = np.where(np.isfinite(g['o'][t]),rng.random(17)>.06,g['k'][t-1])
    compare(g)
