import numpy as np
from test_s3_145 import case


def complete(g):
    day = g['c'][8::9]
    x = day/120
    x[:,:3] = 1.
    idx = np.arange(len(day))
    g.update(day=day,row=idx>=1,hh=x,passed=np.ones_like(day,bool),fresh=np.isfinite(day),week=idx//5)
    return g


def compare(g):
    import s3last149,rules149,peer149
    from dated148 import clock
    g.update(rules149.features(g))
    for k,v in peer149.features(g).items():
        np.testing.assert_array_equal(g[k],v)
    ans = {}
    for key,target in rules149.plan(g).items():
        grid = g
        if key in 'CJR':
            u = g[key+'right']
            grid = dict(g,right=u,month=clock(u))
        for d in ((1,2),(2,1),(2,2),(1,1)):
            a,w = rules149.execute(grid,key,d,target)
            b,v = peer149.execute(grid,key,d,target)
            for k in a:
                np.testing.assert_array_equal(a[k],b[k],err_msg=key+k)
            np.testing.assert_array_equal(a['fills'].cumsum(0),w>0)
            np.testing.assert_array_equal(w,v)
            assert w.sum(1).max()<=3 and not ((a['fills']>0)&~grid['right']).any()
            ans[key] = w
    return ans


def test_transfer():
    g = case()
    g['k'][22:,0] = False
    g['c'][19:25,0] = 101
    w = compare(complete(g))
    assert w['A'][24,0] and not w['H'][24,0]
    assert not w['A'][21,1] and w['P'][21,1]


def test_fee():
    g = case()
    g['c'][26,3] = 100.05
    g['c'][28,3] = 101
    w = compare(complete(g))
    assert w['B'][27,0] and not w['G'][27,0]
    assert not w['B'][30,0] and w['Q'][30,0] and w['B'][32,3]


def test_rank():
    g = complete(case())
    g['hh'][3,2] = .7
    g['day'][3,2] = 80
    w = compare(g)
    assert w['C'][35,2] and not w['C'][36,2] and w['C'][38,3]


def test_stress():
    from test_s3_126 import tape
    rng = np.random.default_rng(149)
    g = tape(540)
    g['right'][9:] = (np.arange(17)//3==((np.arange(9,540)//27)%3)[:,None])
    g['o'][rng.random(g['o'].shape)<.05] = np.nan
    g['c'] = g['o']+rng.normal(size=g['o'].shape)
    for t in range(1,len(g['o'])):
        g['k'][t] = np.where(np.isfinite(g['o'][t]),rng.random(17)>.06,g['k'][t-1])
    compare(complete(g))
