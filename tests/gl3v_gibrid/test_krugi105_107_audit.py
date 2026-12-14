import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit105',Path('docs/plany/gibrid/proverka/krugi105_107.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_after_gap_and_before_gap_have_opposite_directions():
    q=pd.to_datetime(['2022-02-22','2022-02-24','2022-02-25'])
    np.testing.assert_array_equal(a.weights(q,105,1),[0.,1.,.5])
    np.testing.assert_array_equal(a.weights(q,106,1),[.5,1.,0.])
    np.testing.assert_array_equal(a.weights(q,107,1),[.5,1.,.5])


def test_decay_counts_fixed_working_sessions_not_calendar_days():
    q=pd.to_datetime(['2022-02-21'])
    np.testing.assert_array_equal(a.weights(q,106,1),0.)
    np.testing.assert_array_equal(a.weights(q,106,2),.25)
    np.testing.assert_allclose(a.weights(q,107,2),1/3,rtol=0,atol=1e-15)


def test_plain_weekend_is_not_holiday_risk():
    assert not a.opens_after_holiday(pd.Timestamp('2022-02-14'))
    assert a.opens_after_holiday(pd.Timestamp('2022-02-24'))
    assert a.shifted(pd.Timestamp('2022-02-22'),1)==pd.Timestamp('2022-02-24')


def test_nine_unmasked_premiums_equal_fixed_mean(monkeypatch):
    series=pd.Series([1.]*62+[2.],index=pd.date_range('2019-01-01',periods=63));date=series.index[-1]+pd.Timedelta(days=1)
    monkeypatch.setattr(a.old,'premium',lambda period:series);a.premium.cache_clear()
    expected=[]
    for N in (5,22,63):expected.extend([2**(2+2/N),16.,4*(1+3/N)])
    np.testing.assert_allclose(a.premium('synthetic',(date,)),np.mean(expected))
    a.premium.cache_clear()


def test_incomplete_premium_history_contributes_neutral_units(monkeypatch):
    series=pd.Series([np.nan]*63,index=pd.date_range('2019-01-01',periods=63));date=series.index[-1]+pd.Timedelta(days=1)
    monkeypatch.setattr(a.old,'premium',lambda period:series);a.premium.cache_clear()
    np.testing.assert_array_equal(a.premium('synthetic',(date,)),1.)
    a.premium.cache_clear()
