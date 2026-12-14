import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit117',Path('docs/plany/gibrid/proverka/krugi117_119.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def bars():
    begin=pd.date_range('2019-01-03 10:00',periods=12,freq='10min')
    return pd.DataFrame({'begin':begin,'end':begin+pd.Timedelta(minutes=9,seconds=59),'close':np.arange(100,112,dtype=float)})


def test_day_direction_and_early_baseline():
    d=a.daily(bars());np.testing.assert_allclose(d.iloc[0],np.log(111/102))


def test_end_boundary_strict_and_minimum_ten_bars():
    raw=bars().iloc[:9].copy();last=raw.iloc[-1:].copy();last['begin']=pd.Timestamp('2019-01-03 18:20');last['end']=pd.Timestamp('2019-01-03 18:30')
    assert a.daily(pd.concat([raw,last])).empty
    last['end']=pd.Timestamp('2019-01-03 18:29:59');assert len(a.daily(pd.concat([raw,last])))==1


def test_rms_is_strictly_previous_and_gap_neutral():
    history=pd.Series([1.,2.,3.,100.],index=pd.to_datetime(['2019-01-01','2019-01-02','2019-01-03','2019-01-20']))
    dates=pd.Series(pd.to_datetime(['2019-01-03','2019-01-04','2019-01-20']))
    x=a.normalized(dates,history,2,-1)
    np.testing.assert_allclose(x[0],-3/np.sqrt(2.5));assert np.isnan(x[1]) and np.isnan(x[2])


def test_zero_scale_and_missing_instrument_are_neutral():
    history=pd.Series([0.,0.,1.],index=pd.date_range('2019-01-01',periods=3));dates=pd.Series(pd.to_datetime(['2019-01-03']))
    assert np.isnan(a.normalized(dates,history,2,1)[0])
    values=np.array([[1.,np.nan,2.]])
    for n in (117,118,119):np.testing.assert_array_equal(a.consensus(values,n),1.)


def test_three_consensus_formulas_and_clipping():
    values=np.array([[3.,2.,-1.],[2.,1.,.5],[-3.,-2.,1.]])
    np.testing.assert_allclose(a.consensus(values,117),np.exp(np.array([2.,1.,-2.])/8))
    np.testing.assert_allclose(a.consensus(values,118),np.exp(np.array([0.,.5,0.])/8))
    np.testing.assert_allclose(a.consensus(values,119),np.exp(np.array([2.,.5,0.])/8))
    history=pd.Series([.1,.1,10.],index=pd.date_range('2019-01-01',periods=3))
    np.testing.assert_array_equal(a.normalized(pd.Series(pd.to_datetime(['2019-01-03'])),history,2,1),3.)


def test_future_values_cannot_change_past_scale():
    history=pd.Series(np.arange(1,11,dtype=float),index=pd.date_range('2019-01-01',periods=10));changed=history.copy();changed.iloc[6:]=999.
    dates=pd.Series(pd.date_range('2019-01-01',periods=6))
    for N in (2,5):np.testing.assert_array_equal(a.normalized(dates,history,N,1),a.normalized(dates,changed,N,1))
