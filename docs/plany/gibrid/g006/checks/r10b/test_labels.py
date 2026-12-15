import numpy as np
import pandas as pd
import pytest
from labels import energy_sign,observed_days,from_queries,UnresolvedEnergy


def day(prices,minutes=None):
    if minutes is None:minutes=[10*60,18*60,18*60+10,18*60+20]
    return pd.DataFrame(dict(timestamp=pd.Timestamp('2018-12-28')+pd.to_timedelta(minutes,unit='min'),open=np.ones(len(prices)),close=np.asarray(prices,float)))


def test_exact_energy_zero_tie_inverse_and_positive():
    assert energy_sign(np.ones(4),np.array([2.,2.,1.,1.]),[0,1,1,1])['z']==0
    assert energy_sign(np.ones(4),np.array([2.,.5,1.,1.]),[0,1,1,1])['cancelled']
    assert energy_sign(np.ones(4),np.ones(4),[0,1,1,1])['zero']
    a=energy_sign(np.ones(4),np.array([1.,2.,1.,1.]),[0,1,1,1]);assert a['z']==1 and a['lower']>0
    with pytest.raises(UnresolvedEnergy):energy_sign(np.ones(4),np.array([2.,4.,1.,1.]),[0,1,1,1],work_sequence=())


def test_grid_no_fill_and_invalid():
    a=observed_days(day([1.,2.,1.,1.]));assert next(iter(a.values()))['M']==0
    b=day([1.,2.,1.,1.]).iloc[:-1];assert next(iter(observed_days(b).values()))['M']==0
    b=day([1.,2.,1.,1.]).iloc[:1];assert next(iter(observed_days(b).values()))['reason']=='no_late'
    b=day([0.,2.,1.,1.]);assert next(iter(observed_days(b).values()))['reason']=='invalid'
    b=day([1.,1.,1.,1.]);assert next(iter(observed_days(b).values()))['reason']=='zero'
    b=day([1.,2.,1.,1.],minutes=[10*60,18*60,18*60+10,18*60+21]);assert next(iter(observed_days(b).values()))['M']==0
    b=day([1.,2.,1.,1.],minutes=[10*60,18*60+1,18*60+11,18*60+21]);assert next(iter(observed_days(b).values()))['reason']=='no_late'


def test_queries_use_last_axis_day_not_last_valid_and_no_future():
    axis=pd.DataFrame(dict(ticker='A',date=pd.to_datetime(['2018-12-28','2018-12-29','2019-01-03'])))
    q=pd.DataFrame(dict(ticker='A',date=pd.to_datetime(['2019-01-03'])))
    d=observed_days(day([1.,2.,1.,1.]));first=from_queries(q,axis,{'A':d})
    assert first.d.iloc[0]==pd.Timestamp('2018-12-29') and first.M.iloc[0]==1 and first.reason.iloc[0]=='no_day'
    truncated=from_queries(q,axis[axis.date.lt(q.date.iloc[0])],{'A':d});pd.testing.assert_frame_equal(first,truncated,check_exact=True)
    d[pd.Timestamp('2019-01-03')]=dict(M=0,Z=1,reason='ok',work=0)
    pd.testing.assert_frame_equal(first,from_queries(q,axis,{'A':d}),check_exact=True)
    with pytest.raises(AssertionError):from_queries(q.assign(rv=1.),axis,{'A':d})
