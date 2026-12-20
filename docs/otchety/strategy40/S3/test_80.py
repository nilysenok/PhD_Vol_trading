import numpy as np
from test_79 import dummy
from rank import ranks
import rules80
import peer80


def test_break():
    p = np.ones(127)
    p[-42:] = 2.
    p[-6] = 1.
    for mod in (rules80,peer80):
        a,b,c = mod.score(p,False)
        assert a==0 and b==5 and c==0


def test_stability():
    f = dummy()
    f.close += np.random.default_rng(413).uniform(-4,4,f.close.shape)
    r,s = ranks(80,f)
    f.close[147]*=3
    r1,s1 = ranks(80,f)
    np.testing.assert_array_equal(s[:,147],s1[:,147])
    for k in 'ABC':
        assert np.all(r[k][147]==r1[k][147])
