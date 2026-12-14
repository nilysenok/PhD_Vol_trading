import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug237_239 import adjust


def test_equal_and_future():
    p = pd.DataFrame(dict(ticker=list('AABA'),state=[1,3,5,1],date=[1,2,2,4],
                          tp=[2,3,3,5],rv=[2.,4.,3.,1.],M=1.,L=1.,D=0.,
                          H152_P22=1.,C=1.,w=0.,f_harj=[2.,1.5,2.,1.]))
    for n in (237,238,239):
        other = adjust(p.assign(rv=[2.,4.,3.,100.]),n)
        for key,z in adjust(p,n).items():
            np.testing.assert_array_equal(z.Wnew[:3],0.)
            assert 0<z.Wnew[3]<=1 and z[f'H{n}_{key}'][3]==1.
            np.testing.assert_array_equal(z.Wnew,other[key].Wnew)
