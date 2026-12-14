from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit120',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi120_122.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def bars(count=24):
    times=pd.date_range('2020-01-01 10:00',periods=count,freq='10min')
    return pd.DataFrame({'timestamp':times,'open':10.,'close':11.,'low':9.,'high':12.})


def test_exact_daily_estimators_and_cutoff():
    b=bars();r=np.log(11/10);w=np.log(12/9)
    expected={120:24*r*r,121:24*(w/(2*np.sqrt(np.log(2))))**2,122:24*(w*w/2-(2*np.log(2)-1)*r*r)}
    late=bars(1);late['timestamp']=pd.Timestamp('2020-01-01 18:30');late['close']=1e6
    for n,value in expected.items():
        np.testing.assert_allclose(a.daily(pd.concat([b,late]),n).iloc[0],value)
        assert a.daily(b.iloc[:23],n).empty
    with pytest.raises(AssertionError):a.daily(pd.concat([b,b.iloc[:1]]),120)


def test_calibration_current_in_U_excluded_from_C():
    index=pd.date_range('2020-01-01',periods=130)
    J=pd.Series(np.arange(1.,131.),index=index);rv=2*J
    actual=a.level(J,rv,1,22)
    k=30;U=np.mean([J.iloc[k],J.iloc[k-4:k+1].mean(),J.iloc[k-21:k+1].mean()])
    np.testing.assert_allclose(actual.iloc[k],2*U)
    mutated=rv.copy();mutated.iloc[k:]*=100
    np.testing.assert_array_equal(actual.iloc[:k+1],a.level(J,mutated,1,22).iloc[:k+1])
    assert np.isnan(a.level(J,rv,22,22).iloc[124])
    assert np.isfinite(a.level(J,rv,22,22).iloc[125])


def test_missing_rv_and_own_J_grid():
    index=pd.date_range('2020-01-01',periods=40);J=pd.Series(1.,index=index);rv=pd.Series(2.,index=index)
    rv.iloc[10]=np.nan
    assert np.isnan(a.level(J,rv,1,22).iloc[30])
    assert np.isfinite(a.level(J,rv,1,22).iloc[33])
    sparse=J.drop(index[10]);rv.loc[index[10]]=1e6
    np.testing.assert_allclose(a.level(sparse,rv,1,22).iloc[-1],2.)


def test_clipping_preserves_dividend_addition_and_missing_returns_P():
    level=np.array([100.,.001,np.nan]);baseline=np.full(3,4.);D=np.full(3,3.);V=np.full(3,5.)
    m=a.multiplier(level,baseline,D,V)
    np.testing.assert_allclose(m,[13/8,5.5/8,1.])
    np.testing.assert_allclose(m[:2]*(D+V)[:2]-D[:2],V[:2]*np.array([2.,.5]))
