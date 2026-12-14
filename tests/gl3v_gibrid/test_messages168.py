import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug168_170 import messages,stream


def test_repeated_missing_and_cancel():
    t = pd.Timestamp('2018-02-01')
    d = pd.DataFrame(dict(known=pd.date_range(t,periods=4),isin='XX',ref='r',ticker='X',
                     record=[pd.NaT,pd.NaT,t+pd.Timedelta(days=6),pd.NaT],
                     cash=[0,0,2,0],cancel=['False']*3+['True']))
    g = messages(d)
    assert list(g.kind)==[0,2,1,1]
    assert list(g.status)==[1,1,2,0]
    p = pd.DataFrame(dict(ticker='X',date=pd.date_range(t,periods=27)))
    for n in (168,169,170):
        x = stream(p,g,n)
        np.testing.assert_array_equal(x[:3],stream(p,messages(d.iloc[:3]),n)[:3])
        assert (x[25:]==0).all()
        assert x.max()<=1
    assert stream(p,g,168)[22,0]==0
    assert stream(p,g,169)[3,0]==1
    assert stream(p,g,170)[6,1]>0
    assert stream(p,g,170)[7,1]==0
