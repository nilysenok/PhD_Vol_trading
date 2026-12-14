import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug300_302 import conditional,vote


def test_previsible():
    dates = pd.date_range('2018-01-01',periods=5)
    p = pd.DataFrame(dict(ticker=['A','A','A','B','A'],date=dates,tp=dates+pd.Timedelta(days=1),
                          L=1.,f_harj=2.,rv=2.,M=1.,C=1.,D=0.,state=[1,1,1,1,2],w=0.25))
    for n in (300,301,302):
        for key,d in conditional(p,n):
            np.testing.assert_array_equal(d.Wnew.iloc[[0,1,4]],.25)
            assert d.Wnew[2]>.25 and d.Wnew[3]>.25
            altered = p.copy()
            altered.loc[1:,'rv']=.1
            r = dict(conditional(altered,n))[key]
            np.testing.assert_array_equal(d.Wnew[:3],r.Wnew[:3])
        np.testing.assert_array_equal(vote(p.assign(L=2.),n),0.)
