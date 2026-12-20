import numpy as np
import rules106,peer106


def check(p,k):
    t = np.arange(len(k))
    t[100:] += 1
    a,b = (m.signals(t,t,p,p,p,p,k,~k) for m in (rules106,peer106))
    for s in a:
        np.testing.assert_array_equal(a[s][1],b[s][1])
    return a


def test_reversal():
    p = np.arange(120.)+1
    p[:8] = [1,6,6,5,4,4,5,6]
    k = np.ones(120,bool)
    assert check(p,k)['C'][1][6]
    p[4:6] = 3.5
    assert not check(p,k)['C'][1][6]
    k[2] = False
    assert not check(p,k)['C2'][1][6]


def test_short_lives():
    rng = np.random.default_rng(39)
    p = np.round(rng.random(2000),1)
    k = rng.random(2000)>.04
    a = check(p,k)
    for s in 'ABC':
        assert (a[s][1]!=a[s+'2'][1]).any()
        assert not a[s][1][~k].any()
