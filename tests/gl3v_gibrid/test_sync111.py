import pandas as pd
import pytest
import numpy as np
from models_v2.gl3v.gibrid.krug111_113 import clean,relative,sums


def test_cutoff():
    t = pd.date_range('2015-03-10 09:00',periods=60,freq='10min')
    p = pd.DataFrame(dict(timestamp=t,high=2.,low=1.,open=1.,close=1.5))
    a = clean(p)
    assert len(a)==51 and a.index.max()==pd.Timestamp('2015-03-10 18:20')
    assert sums(a.r[:23]).isna().all()
    assert sums(a.r[:24]).item()==pytest.approx(24*np.log(1.5))
    p.loc[p.timestamp.dt.hour.eq(18)&p.timestamp.dt.minute.ge(30),'close'] = 9999
    pd.testing.assert_frame_equal(a,clean(p))
    with pytest.raises(ValueError):
        clean(pd.concat([p,p.head(1)]))


def test_past_positive():
    p = pd.DataFrame(dict(a=[1.,np.nan,2.,4.,8.,12.]))
    q = relative(p,3)
    assert q.loc[4,'a']==4.
    p.loc[5,'a'] = 0.1
    pd.testing.assert_frame_equal(relative(p,3).loc[:4],q.loc[:4])
