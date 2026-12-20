import numpy as np


def example():
    rng = np.random.default_rng(140)
    c = 100+rng.normal(size=(90,17))
    k = np.zeros_like(c,bool)
    k[10:,0] = True
    k[70:,1] = True
    hh = np.broadcast_to(np.arange(17),(10,17)).astype(float)
    r = np.zeros_like(hh,bool)
    r[6:,13:16] = True
    d = dict(h1=c,h1k=k,c=c[8::9],hh=hh,fresh=np.ones_like(hh,bool),right=r)
    d['c'][6,13] = 85
    return d


def test_common():
    from s3rating import matched
    d = example()
    d['h1'][70,0] = np.nan
    x = matched(140,d)
    assert x['C'][13] and not x['J'][13]
    assert x['A'][0]==-x['A'][1]
    d['h1'][10,0] = 50
    y = matched(140,d)
    assert x['A'][0]==y['A'][0] and x['H'][0]!=y['H'][0]


def test_short():
    from s3rating import matched
    d = example()
    d['h1k'][-1,1] = False
    x = matched(140,d)
    assert np.isnan(x['A']).all() and np.isfinite(x['B'][0])
