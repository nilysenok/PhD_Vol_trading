import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug288_290 import density


def test_density():
    t = pd.Timestamp('2019-04-04')
    p = pd.DataFrame(dict(ticker=range(17),date=t))
    e = pd.DataFrame(dict(ticker=[0,0,1,1,2],kind=[279,280,279,280,279],
                          known=t+pd.to_timedelta([0,-1,-2,0,1],unit='D')))
    for n,first,other in [(288,15/16,0),(289,1/16,0),(290,1/16,2/16)]:
        a = density(p,e,n)
        np.testing.assert_array_equal(a[:2,0],first)
        np.testing.assert_array_equal(a[2:,0],other)
        np.testing.assert_array_equal(a[:,1:],0.)
        np.testing.assert_array_equal(a,density(p,e.iloc[:-1],n))
