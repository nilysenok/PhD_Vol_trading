import numpy as np


def tape(n=54):
    p = np.ones((n,17))*100
    r = np.zeros_like(p,bool)
    r[9:,:3] = True
    k = r.copy()
    k[17:] = False
    return dict(o=p,c=p.copy(),v=p*1000,k=k,right=r,month=np.arange(n)//27,div=p*0)


def both(g,key,delays=(1,1)):
    import s3fraction,rules126,peer126
    f = rules126.features(g)
    for name,z in peer126.features(g).items():
        np.testing.assert_array_equal(z,f[name])
    g.update(f)
    x,w = rules126.execute(g,key,delays,None)
    y,v = peer126.execute(g,key,delays,None)
    for name in x:
        np.testing.assert_array_equal(x[name],y[name])
    np.testing.assert_array_equal(w,v)
    for name,v in s3fraction.money.alternative(g,w).items():
        np.testing.assert_allclose(s3fraction.money.account(g,w)[name],v,atol=1e-12)
    return w


def test_stages():
    g = tape()
    g['v'][11,0] *= 4
    g['c'][11,0] += .2
    np.testing.assert_allclose(both(g,'A')[11:14,:2],[[.2,.2],[.4,.4],[1,.6]])
    np.testing.assert_allclose(both(g,'B')[11:14,:2],[[.2,.2],[.2,.2],[1,.2]])
    g['v'][17,0] *= 3
    np.testing.assert_array_equal(both(g,'C')[18:21,:2],[[.5,.5],[0,.5],[0,0]])
    np.testing.assert_array_equal(both(g,'G')[18:21,0],[.5,.5,0])
    g['k'][10,1] = False
    assert both(g,'A',(1,2))[12,1]==.2


def test_lag():
    g = tape()
    before = both(g,'A')
    g['v'][11:,:] *= 8
    after = both(g,'A')
    np.testing.assert_array_equal(before[:13],after[:13])
    assert not np.array_equal(before[13:],after[13:])
    assert g['observed'][18,0]==17
    g['v'][9:18,0] = np.nan
    both(g,'C')
    assert g['observed'][18,0]==-1


def test_stress():
    rng = np.random.default_rng(126)
    g = tape(450)
    g['k'] = rng.random(g['o'].shape)>.3
    g['v'] *= rng.random(g['v'].shape)*5
    g['c'] += rng.normal(size=g['c'].shape)
    g['right'][27:54,:2] = False
    g['o'][38:41,2] = np.nan
    g['c'][38:41,2] = np.nan
    g['k'][38:41,2] = g['k'][37,2]
    for delays in ((1,1),(2,2),(1,2),(2,1)):
        for key in 'ABCHG':
            both(g,key,delays)
