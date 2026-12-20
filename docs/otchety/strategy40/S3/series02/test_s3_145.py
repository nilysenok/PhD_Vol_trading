from test_s3_126 import tape
import numpy as np


def case():
    g = tape(108)
    g['right'][27:,:3] = False
    g['right'][27:,3:6] = True
    g['k'][:] = True
    g['c'][20:27,1] = 90
    return g


def compare(g):
    import s3fraction,rules145,peer145
    g.update(rules145.features(g))
    for k,v in peer145.features(g).items():
        np.testing.assert_array_equal(g[k],v)
    ans = {}
    for key,target in rules145.plan(g).items():
        for d in ((1,2),(2,1),(2,2),(1,1)):
            a,w = rules145.execute(g,key,d,target)
            b,v = peer145.execute(g,key,d,target)
            for k in a:
                np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(w,v)
            assert w.sum(1).max()<=3 and not ((a['fills']>0)&~g['right']).any()
            ans[key] = a
    return ans


def test_order():
    g = case()
    x = compare(g)
    assert x['A']['fills'][27,1]==-1 and x['G']['fills'][27,0]==-1
    assert x['C']['held'][53,0] and x['J']['held'][53,1]
    assert x['C']['fills'][54,0]==-1
    assert x['B']['fills'][29,3]==1 and x['B']['fills'][31,2]==-1
    assert x['H']['fills'][27].sum()==-3


def test_missing():
    g = case()
    g['o'][29,3] = g['c'][29,3] = np.nan
    x = compare(g)
    assert x['B']['held'][31,2]
    g['k'][27:,3:6] = False
    y = compare(g)
    assert y['B']['held'][53,2] and not y['B']['held'][54,2]


def test_busy():
    rng = np.random.default_rng(145)
    g = tape(540)
    g['right'][9:] = (np.arange(17)//3==((np.arange(9,540)//27)%3)[:,None])
    g['k'][:] = True
    g['o'][rng.random(g['o'].shape)<.15] = np.nan
    g['c'] = g['o']+rng.normal(size=g['o'].shape)
    compare(g)
