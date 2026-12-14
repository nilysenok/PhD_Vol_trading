from models_v2.gl3v.gibrid.precision529a import refine
import numpy as np
import pytest


def test_limits():
    a = np.array([])
    assert refine(1.,a,a,a)==1.
    a = np.ones(3)
    assert refine(1.,a,a,a)==1.
    z,l,u = np.array([1.e20,1.]),np.array([.1,.5]),np.array([.2,2.])
    assert refine(1.+1.e-13,z,l,u)==1.
    with pytest.raises(ValueError):
        refine(1.1,z,l,u)
