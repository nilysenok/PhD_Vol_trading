import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug324_326 import features,drivers


def test_history_and_source_date():
    d = pd.date_range('2018-01-01',periods=25)
    r = pd.Series(1.,index=d)
    r.iloc[-2:] = [2.,5.]
    a = pd.DataFrame(1.,index=d,columns=range(17))
    a.iloc[0,0]=0
    a.iloc[-2,0]=2.
    p = pd.DataFrame(dict(date=[d[0],d[22],d[23],d[24],d[-1]+pd.Timedelta(days=8)],ticker=0))
    for n in (324,325,326):
        times,x = features(p,*drivers(r,a),n)
        assert pd.isna(times.iloc[0]) and times.iloc[3]==d[23]
        np.testing.assert_array_equal(x[[0,1,2,4]],0)
        assert x[3,0]>0
        np.testing.assert_array_equal(x[:4],features(p,*drivers(r.iloc[:-1],a),n)[1][:4])
