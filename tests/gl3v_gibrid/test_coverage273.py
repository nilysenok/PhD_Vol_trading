import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.coverage273 import repeated


def test_repeated():
    z = pd.DataFrame(dict(ticker=list('AAAAB'),date=[1,2,3,4,5],tp=[2,3,4,5,6],
                          x1=[1,1,0,1,1],x2=[0,0,1,1,1],x3=0))
    live,prior = repeated(z)
    np.testing.assert_array_equal(live,True)
    np.testing.assert_array_equal(prior,[False,False,False,True,False])
