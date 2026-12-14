import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug282_284 import stages


def test_stages():
    day = pd.Timestamp('2018-01-02')
    p = pd.DataFrame(dict(ticker='A',date=day,PF=day+pd.to_timedelta([0,2,4,6,9,10,27],unit='D')))
    e = pd.DataFrame(dict(ticker=['A'],date=day,known=day,plan=day+pd.Timedelta('6d')))
    np.testing.assert_array_equal(stages(p,e,284)[:4],np.eye(3)[[0,1,2,2]])
    np.testing.assert_array_equal(stages(p,e,283)[4:],np.eye(3))
    np.testing.assert_array_equal(stages(p,e,282)[:3],np.eye(3)[[1,1,0]])
    np.testing.assert_array_equal(stages(p,e.assign(plan=day),284)[0],[0,0,1])
