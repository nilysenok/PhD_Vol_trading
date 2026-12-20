import numpy as np
import rules107,peer107


def compare(t,p,k):
    args = t,t,p,p,p,p,k,np.ones_like(k)
    a,b = (m.signals(*args) for m in (rules107,peer107))
    for key in a:
        np.testing.assert_array_equal(a[key],b[key])
    return a


def test_support():
    t = np.delete(np.arange(540),20)
    p = 100+t.astype(float)
    k = (t<350)|((t>370)&(t<400))
    a = compare(t,p,k)
    assert not a['A'][t==368] and a['A'][t==400]
    p[t>=410] = 1
    assert not compare(t,p,k)['A'][t==500]


def test_counts():
    rng = np.random.default_rng(77)
    t = np.delete(np.arange(900),[20,21,107,300,700])
    p = rng.random(len(t))
    k = rng.random(len(t))>.03
    a = compare(t,p,k)
    assert (a['B']!=k).any() and (a['C']!=k).any()
