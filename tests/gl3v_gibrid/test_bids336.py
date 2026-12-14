import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug336_338 import classify,news


def test_available_next_day_and_future_invariance():
    a = pd.DataFrame(dict(isin=['a']*4,ticker=['A']*4,ref=[1,1,1,2],id=range(4),
                          timestamp=['2016-01-01','2016-01-01','2016-01-04','2016-02-01']))
    p = pd.DataFrame(dict(date=pd.date_range('2016-01-01',periods=24),ticker='A'))
    e = classify(a)
    for n in (336,337,338):
        np.testing.assert_array_equal(news(p,e,n),news(p,classify(a.iloc[:-1]),n))
    x = news(p,e,336)
    np.testing.assert_array_equal((x>0).sum(axis=0),[3,5,14])
    assert x.max()==np.log(2) and not x[0].any() and not x[-1].any()
    assert np.flatnonzero(news(p,e,337)[:,0])[0]==4
    np.testing.assert_array_equal(x,news(p.assign(date=p.date+pd.Timedelta(days=252)),e,338))
    assert not news(p.assign(ticker='B'),e,336).any()
