import numpy as np
from phase import signals,trades
import rules81


def example():
    n = 180
    p = np.ones((n,17))*100
    k = np.zeros_like(p,bool)
    k[55:71] = True
    p[55:71] = 103
    p[63] = 100
    g = dict(k=k,c=p,o=p,h=p+1,l=p-1,end=np.arange(n)%9==8)
    g['l'][55] = 99
    g['l'][58] = 101.5
    return g


def test_confirm():
    g = example()
    s = signals(g,81)
    for k,i in zip('ABC',(59,58,64)):
        assert np.where(s[k][:,0])[0].tolist()==list(range(i,71))
    g['c'][64] = 100
    assert not signals(g,81)['C'].any()


def test_money():
    g = example()
    g['div'] = np.zeros_like(g['o'])
    g['div'][55,0] = 1.
    fills = np.zeros_like(g['o'],int)
    fills[5,0],fills[55,0],fills[90,1] = 1,-1,1
    t = trades(g,dict(fills=fills,held=fills.cumsum(0)))
    np.testing.assert_allclose(t[:,3],[(np.log(1.04)-.001)*100/3,-.05/3])
