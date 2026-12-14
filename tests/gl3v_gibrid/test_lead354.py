import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug354_356 import daily,lead


def test_lag_and_no_roll():
    x,y = np.eye(5)[[2,0]],np.eye(5)[[1,4]]
    assert lead(x,y)[355][0]==lead(y,x)[356][0]==1
    assert np.isnan(lead(x,y)[355][1])
    assert lead(x,y)[354][0]==lead(x,y)[356][0]==0


def test_incomplete_scale_future():
    t = pd.date_range('2015-01-01 10:00',periods=67)
    stamps = [d+pd.Timedelta(minutes=i*10) for d in t for i in range(51)]
    g = np.random.default_rng(42)
    a = pd.DataFrame(dict(timestamp=stamps,open=1.,low=.8,high=1.2,
                          volume=g.integers(10,100,len(stamps)),close=g.uniform(.9,1.1,len(stamps))))
    x = daily(a.iloc[1:])
    assert len(x)==66 and x[354].count()==3
    a.loc[a.timestamp>=t[-1],'volume'] = 1
    b = daily(a.iloc[1:].assign(volume=a.volume*8))
    pd.testing.assert_frame_equal(x.iloc[:-1],b.iloc[:-1],check_exact=True)
