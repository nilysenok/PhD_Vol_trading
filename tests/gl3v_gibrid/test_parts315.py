import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug315_317 import estimate


def test_future_perturbations():
    d = pd.date_range('2018-01-01',periods=8)
    q = pd.DataFrame(dict(ticker="A",date=d,tp=d+pd.Timedelta(days=1),rv=2.,w=.5,
                          C=1.,M=1.,D=0.,L=1.,f_harj=1.,H152_P22=1.,gC=1,gP=0,gS=1))
    j = np.zeros(8)
    a = estimate(q,j,315)
    j[1:] = 1.
    b = estimate(q.assign(rv=[2.]+[10.]*7),j,315)
    for k in a:
        assert (a[k].prob==0).all() and (a[k].sizeJ==0).all()
        np.testing.assert_array_equal(b[k].B,0.)
        for name in ['normal','prob','sizeJ']:
            np.testing.assert_array_equal(a[k][name][:3],b[k][name][:3])
        assert b[k].sizeJ.iloc[3]>0
