from test_s3_145 import case
import numpy as np


def compare(g):
    import s3fraction,rules146,peer146
    g['l'] = np.minimum(g['o'],g['c'])-.1
    g.update(rules146.features(g))
    for k,v in peer146.features(g).items():
        np.testing.assert_array_equal(g[k],v)
    ans = {}
    for key,target in rules146.plan(g).items():
        for d in ((1,2),(2,1),(2,2),(1,1)):
            a,w = rules146.execute(g,key,d,target)
            b,v = peer146.execute(g,key,d,target)
            for k in a:
                np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(w,v)
            assert w.sum(1).max()<=3 and not ((a['fills']>0)&~g['right']).any()
            ans[key] = w
    return ans


def test_replacement():
    g = case()
    g['c'][29,1] = 85
    g['c'][30,1] = 80
    g['c'][30,3] = 99
    x = compare(g)
    assert x['C'][31,1]==.5 and x['C'][32,1]==0 and x['J'][31,1]==0
    assert x['P'][27,1]==0 and x['H'][26,1]==1


def test_sale():
    g = case()
    g['k'][35:,0] = False
    g['c'][39,3] = 101
    x = compare(g)
    assert x['B'][35,0] and not x['B'][36,0]
    assert x['G'][38,3] and not x['B'][40,3] and x['B'][41,3]
    assert x['C'][53,1]==.5 and x['C'][54,1]==0


def test_holes():
    g = case()
    g['o'][53:56,1] = g['c'][53:56,1] = np.nan
    x = compare(g)
    assert x['C'][55,1]==.5 and not x['C'][56,1]


def test_stress():
    from test_s3_126 import tape
    rng = np.random.default_rng(146)
    g = tape(540)
    g['right'][9:] = (np.arange(17)//3==((np.arange(9,540)//27)%3)[:,None])
    g['o'][rng.random(g['o'].shape)<.05] = np.nan
    g['c'] = g['o']+rng.normal(size=g['o'].shape)
    for t in range(1,len(g['o'])):
        g['k'][t] = np.where(np.isfinite(g['o'][t]),rng.random(17)>.06,g['k'][t-1])
    compare(g)
