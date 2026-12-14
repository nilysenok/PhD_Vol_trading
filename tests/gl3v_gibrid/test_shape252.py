import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug252_254 import shapes


def test_shapes():
    p = pd.DataFrame([(i,t,t+1,2. if i==0 and t==21 else 1.)
                      for t in range(90) for i in range(17)],
                     columns=['ticker','date','tp','rv']).assign(H152_P22=1.)
    _,_,v = shapes(p)
    np.testing.assert_array_equal(v[:,:22],0.)
    np.testing.assert_allclose(v[2,22,0],[16/17/22,0,16/17/22])
    np.testing.assert_array_equal(v[:,85:],0.)
    np.testing.assert_allclose(v.sum(axis=2),0.,atol=1.e-15)
    p.loc[p.tp>22,'rv'] *= 1.+p.ticker
    np.testing.assert_array_equal(shapes(p)[2][:,:23],v[:,:23])
