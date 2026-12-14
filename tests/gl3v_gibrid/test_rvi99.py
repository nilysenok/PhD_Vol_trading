import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug99_101 import ratios


@pytest.mark.parametrize('k',[22,63,252])
def test_known(k):
    t = pd.date_range('2015-01-01',periods=k+12)
    p = pd.Series(np.arange(len(t))+1.,index=t)
    dates = pd.Series(t)
    q,last = ratios(dates,p,k)
    assert q.iloc[:k+1].isna().all()
    assert q.iloc[k+1]==pytest.approx((k+1)/np.median(np.arange(1,k+1)))
    assert last.iloc[-1]==t[-2]
    p.iloc[k+1:] *= 100
    pd.testing.assert_series_equal(q[:k+2],ratios(dates,p,k)[0][:k+2])
    gap = pd.Series([t[-1]+pd.Timedelta(days=i) for i in (7,8)])
    assert ratios(gap,p,k)[0].isna().tolist()==[False,True]
