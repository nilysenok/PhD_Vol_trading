import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug285_287 import response


def test_response():
    hist = pd.DataFrame(dict(ticker=['A','B','A'],date=[1,1,5],tp=[2,2,6],
                             x1=1.,x2=0.,x3=0.,rv=[3.,2.,4.],H152_P22=1.))
    p = pd.DataFrame(dict(ticker='A',date=[2,3,6],tp=[7,8,11]))
    for k,b in response(p,hist):
        np.testing.assert_array_equal(b[0],0.)
        np.testing.assert_allclose(b[1],[(2+k*3/19)/(1+k),0.,0.])
        np.testing.assert_array_equal(b[1],b[2])
        np.testing.assert_array_equal(b,dict(response(p,hist.iloc[:2]))[k])
