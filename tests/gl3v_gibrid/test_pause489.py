import numpy as np
from models_v2.gl3v.gibrid.krug489_491 import duration,aligned
from models_v2.gl3v.gibrid.krug474_476 import aligned as original


def test_pause():
    z = np.full((2,50),.001)
    z[0,1:4] = z[0,-2:] = 0.
    z[0,4] = z[1,0] = .2
    assert duration(z)[0,4]==3 and duration(z)[1,0]==0
    r = np.ones((2,51,2))
    r[:,:,1] = -1.
    j = r!=0
    def calc(n):
        return aligned(r,j,abs(r),None,z,n)
    np.testing.assert_array_equal(calc(489)+calc(490),original(r,j,abs(r),None,z,474))
    np.testing.assert_array_equal(calc(490)[0],[[0,1,1],[1,0,1]])
    np.testing.assert_array_equal(calc(489)[1],calc(490)[0])
    np.testing.assert_array_equal(calc(491)[0],calc(490)[0]/4)
    past = calc(491)[0].copy()
    z[1] = 0
    np.testing.assert_array_equal(calc(491)[0],past)
    assert not calc(491)[1].any()
