import numpy as np
import pytest
from models_v2.gl3v.gibrid.g006_dm import bootstrap,autocov,starts


def test_circular():
    for n in [5,22,23,48]:
        y = np.random.default_rng(42).normal(size=n)
        ix = (starts(n,22,110)[:,:,None]+np.arange(22))%n
        z = (y-y.mean())[ix.reshape(110,-1)[:,:n]].sum(axis=1)
        assert bootstrap(y,22,110)[0]==sum(abs(z)>=abs(y.sum())-1.e-14)
    assert bootstrap(np.zeros(25))==(9999,1.)
    with pytest.raises(ValueError):
        bootstrap([1,np.nan])


def test_lag():
    np.testing.assert_allclose(list(autocov([1.,2.,3.],2)),[[0,2/3,2/3],[1,0,0],[2,-1/3,-2/9]])
