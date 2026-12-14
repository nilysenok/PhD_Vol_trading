import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug321_323 import classify,parts


def test_isolated_transmission():
    p = pd.DataFrame(dict(state=[3,0,1]))
    e = np.array([0.,.5,.1])
    for n in (321,322,323):
        x = classify(p,e,n)
        assert list(x.gP)==([1,4,3] if n==322 else [1,0,1])
        assert list(x.gS)==([2,8,4] if n==323 else [2,0,0])


def test_interaction():
    x = pd.DataFrame(dict(normal=[1.],normal0=[1.],prob=[.75],prob0=[.5],sizeJ=[4.],sizeJ0=[2.]))
    np.testing.assert_array_equal(parts(x).mean_abs,[.5,1.,.5])
