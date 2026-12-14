import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug132_134 import cap


def test_saturation():
    z = pd.Series([.5,1,3,6,9,1e4])
    b = pd.Series([1.,1,1,4,4,1])
    v = pd.Series([1.,1,1,1,np.nan,1])
    np.testing.assert_array_equal(cap(z,b,v,132,4),[.5,1,3,5,5,5])
    np.testing.assert_array_equal(cap(z,b,v,134,4),[.5,1,3,3,5,5])
    smooth = cap(z,b,v,133,4)
    assert smooth.iloc[0]==.5 and smooth.iloc[1]==1 and smooth.max()<=5
    assert (smooth<=z).all()
