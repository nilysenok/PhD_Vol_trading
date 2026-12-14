from models_v2.gl3v.gibrid.krug330_332 import probabilities
import numpy as np


def test_direct_horizon():
    s = np.random.default_rng(42).integers(0,4,(120,17))
    for h in (1,5,22):
        a = probabilities(s,h)
        np.testing.assert_array_equal(a[:h+1],.25)
        np.testing.assert_array_equal(a[:101],probabilities(s[:101],h))
        i = s[0,0]
        pair = s[0,:]==i
        n = np.bincount(s[h+1,pair],minlength=4)
        prior = (n+1)/(n.sum()+4)
        expected = (17*prior+np.eye(4)[s[h+1,0]])/18
        np.testing.assert_allclose(a[h+1,0,i],expected)
