import numpy as np


def test_recovery():
    from s3signals import signals
    p = np.array([10,12,12,11,10,9,10,12,12,12,11,12,11,11,12,10,11,12.])[:,None]
    k = np.isin(np.arange(18),[0,1,2,7,8,9,11,14,17])[:,None]
    g = dict(k=k,c=p,o=p,right=p>0,aligned=np.ones(2,bool),lag_index=np.array([100.,90.]))
    x = signals(g,118)
    assert x['B'][7] and not x['C'][7] and x['A'][11] and not x['A'][14]
    g['right'][10] = False
    assert signals(g,118)['C'][11]


def test_prefix():
    from s3signals import signals
    rng = np.random.default_rng(42)
    p = rng.random((540,6))+100
    p[rng.random(p.shape)<.025] = np.nan
    k = rng.random(p.shape)>.13
    g = dict(o=p,c=p,k=k,right=np.repeat(rng.random((6,6))>.5,90,axis=0),
             aligned=rng.random(60)>.1,lag_index=rng.random(60)+1.)
    x = signals(g,118)
    z = signals({key:v[:20 if v.ndim==1 else 180] for key,v in g.items()},118)
    for key in x:
        np.testing.assert_array_equal(x[key][:180],z[key])
