from types import SimpleNamespace
import numpy as np


def tape():
    size = 72
    p = np.ones((size,17))
    rights = np.zeros_like(p,bool)
    rights[:18,:3] = True
    rights[18:,1:4] = True
    month = np.arange(size)>=18
    g = dict(k=np.ones_like(rights),right=rights,c=p,l=p,o=p.copy(),month=month)
    f = SimpleNamespace(ds=np.arange(8),reset=np.arange(8)%8==0,fresh=rights[::9]|True,
                        hh=p[::9].copy(),close=p[::9])
    f.reset[2] = True
    f.hh[1:,3] = 2.
    return g,f


def test_timing():
    from s3pairs import check
    import rules115,peer115
    g,f = tape()
    g['k'][:20,3] = False
    g['o'][29:33,0] = np.nan
    both = rules115,peer115
    stats = [m.measures(g,f) for m in both]
    for x,y in zip(*stats):
        np.testing.assert_array_equal(x,y)
    for key in 'AC':
        x = check(key,g,both,stats,(1,1))
        assert x[4][18,3]==0
        assert np.where(x[2][:,0]<0)[0].tolist()==[33]
        assert np.where(x[2][:,3]>0)[0].tolist()==[35]
    b = check('B',g,both,stats,(1,1))
    assert b[2][:,0].sum()==1 and b[2][:,3].sum()==0


def test_cross():
    from s3pairs import check
    import rules115,peer115
    prices = np.ones((40,17))
    hh = prices.copy()
    hh[25:,3] = 2.
    prices[25:31,3] = 1.5
    start = np.full(40,28)
    stats = hh,prices,start,None,None
    for module in (rules115,peer115):
        assert module.release('B',30*9,0,3,None,stats)
        assert not module.release('B',32*9,0,3,None,stats)
