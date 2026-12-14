import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug228_230 import conditional


def test_groups():
    p = pd.DataFrame(dict(ticker=list('AABA'),state=[1,3,5,1],date=[1,2,2,4],
                          tp=[2,3,3,5],rv=[2.,4.,3.,1.],M=1.,L=1.,D=0.,
                          H152_P22=1.,C=1.,w=0.,f_harj=2.))
    for n,g,h,gi,hi in [(228,6,3,4,2),(229,3,2,1,1),(230,1,1,1,1)]:
        for key,z in conditional(p,n):
            k = int(key[1:])
            np.testing.assert_array_equal(z.Wnew[:3],0.)
            np.testing.assert_allclose(z.Wnew[3],(gi+k*g/(17+h))/(k+hi))
            np.testing.assert_allclose(z[f'H{n}_{key}'],1+z.Wnew)
