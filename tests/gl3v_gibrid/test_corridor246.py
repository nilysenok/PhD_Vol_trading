import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug246_248 import corridor


def test_corridor():
    p = pd.DataFrame(dict(ticker=list('AAAAAB'),date=[1,2,3,4,5,6],
                          tp=[2,3,4,5,6,7],rv=[4.,2.,.5,2.,5.,1.],M=1.,L=1.,D=0.,
                          C=1.,f_harj=2.))
    for n,scale in [(246,1.),(247,np.log(2)),(248,np.log(2))]:
        np.testing.assert_allclose(corridor(p,n),np.repeat(
            np.array([0,0,1,.5,0,0])[:,None]*scale,3,axis=1))
        np.testing.assert_array_equal(corridor(p,n),corridor(p.assign(L=2.,f_harj=1.),n))
