import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug219_221 import levels


def test_history():
    p = pd.DataFrame(dict(ticker=list('AABA'),state=[1,2,1,1],date=[1,2,2,4],
                          tp=[2,3,3,5],rv=[2.,4.,3.,1.],M=1.,L=1.,D=0.))
    a,r,n = levels(p)
    np.testing.assert_array_equal(n,[0,0,0,1])
    g = 179/173
    prior = ((6+22*g)/24)*((5+17*g)/19)/g
    np.testing.assert_allclose(a,[1,1,1,prior])
    np.testing.assert_allclose(r,[1,1,1,(22*prior+2)/23])
    p.loc[3,'rv'] = 999.
    np.testing.assert_array_equal(levels(p),(a,r,n))
