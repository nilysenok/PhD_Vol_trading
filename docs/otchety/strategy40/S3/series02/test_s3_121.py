import numpy as np


def test_clusters():
    from s3hold import signals
    p = np.array([10,11,12,10,11,10,9,8,9,9,8,9,9,7,9,9,8,6,8,7.])[:,None]
    g = dict(o=p,c=p,h=p+1,k=np.arange(len(p))[:,None]<12,right=p>0)
    x = signals(g,121)
    for key,cut in dict(A=11,B=19,C=5,H=6).items():
        assert x[key][:cut].all() and not x[key][cut:].any(),key


def test_changes():
    from s3hold import signals
    rng = np.random.default_rng(42)
    p = rng.integers(10,21,(1200,7)).astype(float)
    p[rng.random(p.shape)<.015] = np.nan
    active = np.logical_xor.accumulate((rng.random(p.shape)<.03).astype(int),axis=0)
    g = dict(c=p,o=p,h=p+2,k=active,right=np.repeat(rng.random((20,7))>.2,60,axis=0))
    x = signals(g,121)
    y = signals({k:v[:620] for k,v in g.items()},121)
    for key in x:
        np.testing.assert_array_equal(x[key][:620],y[key])
