import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug471_473 import movements,aggregate,contrast


@pytest.mark.parametrize('n,sign',[(471,1),(472,-1),(473,0)])
def test_same_bar(n,sign):
    r = np.ones((1,51,17))
    r[0,0,:] = 100
    r[0,10,:2] = [-10,20]
    z = np.ones((1,50))
    z[0,9] = sign*10
    valid,c,j,exc,sel = movements(r,z,n)
    e = aggregate(r,j,exc,sel)
    assert valid.all() and e[0,0,0]==e[0,0,2]>0 and e[0,1,1]==e[0,1,2]>0
    assert e[0,0,1]==e[0,1,0]==0
    if sign:
        assert not aggregate(r,j,exc,np.roll(sel,1,axis=1)).any()
    assert not movements(r,z*0,n)[0].any()
    assert not movements(r*0,z,n)[0].any()


def test_future():
    d = pd.DataFrame(np.ones((70,4)))
    d.iloc[67,0] = 6
    v = contrast(d,5)
    assert v.iloc[0,0]==.25
    d.iloc[68:] *= 10
    np.testing.assert_array_equal(v.iloc[0],contrast(d,5).iloc[0])
