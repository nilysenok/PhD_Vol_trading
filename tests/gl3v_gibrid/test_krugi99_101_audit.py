import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit99',Path('docs/plany/gibrid/proverka/krugi99_101.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_median_excludes_latest_close_and_current_date():
    index=pd.Series([10.,20.,30.,100.,999.],index=pd.date_range('2019-01-01',periods=5))
    dates=pd.Series(pd.to_datetime(['2019-01-04','2019-01-05']))
    q,last=a.ratios(dates,index,3)
    assert np.isnan(q[0]);np.testing.assert_allclose(q[1],5.)
    np.testing.assert_array_equal(last,pd.to_datetime(['2019-01-03','2019-01-04']))


def test_stale_after_seven_calendar_days():
    index=pd.Series([10.,20.,30.,100.],index=pd.date_range('2019-01-01',periods=4))
    q,last=a.ratios(pd.Series(pd.to_datetime(['2019-01-11','2019-01-12'])),index,3)
    assert q[0]==5 and np.isnan(q[1])


def test_normalize_rejects_conflicting_positive_prices():
    raw=pd.DataFrame({'date':pd.to_datetime(['2019-01-01']*3),'close_RVI':[10.,10.,0.]})
    assert len(a.normalize(raw,'2019-01-02'))==1
    raw.loc[1,'close_RVI']=11.
    with pytest.raises(AssertionError):a.normalize(raw,'2019-01-02')


def test_future_prices_cannot_change_past():
    index=pd.Series(np.arange(1,31,dtype=float),index=pd.date_range('2019-01-01',periods=30));cut=pd.Timestamp('2019-01-25')
    other=index.copy();other.loc[other.index>=cut]=999.
    dates=pd.Series(pd.date_range('2019-01-01',cut))
    for N in (3,22):
        q,last=a.ratios(dates,index,N);q2,last2=a.ratios(dates,other,N)
        np.testing.assert_array_equal(q,q2);np.testing.assert_array_equal(last,last2)


def test_filter_does_not_read_future_price():
    raw=pd.DataFrame({'date':pd.to_datetime(['2019-01-01','2019-01-02','2026-03-02']),'close_RVI':[10.,np.nan,999.]})
    normalized=a.normalize(raw,'2019-12-31')
    assert len(normalized)==1 and normalized.index.max()==pd.Timestamp('2019-01-01')


def test_realized_scale_requires_twelve_complete_assets(monkeypatch):
    pieces=[]
    for i in range(17):
        days=pd.date_range('2019-01-01',periods=60 if i<11 else 20)
        p=pd.DataFrame({'ticker':f'T{i}','date':days,'rv':.001})
        for col in a.composite.states.NUM[1:]:p[col]=.0002
        pieces.append(p)
    raw=pd.concat(pieces,ignore_index=True)
    monkeypatch.setattr(a.composite.states,'source',lambda end:raw)
    a.realized.cache_clear()
    result=a.realized('full',(pd.Timestamp('2019-03-05'),))
    assert result.isna().all()
    a.realized.cache_clear()
