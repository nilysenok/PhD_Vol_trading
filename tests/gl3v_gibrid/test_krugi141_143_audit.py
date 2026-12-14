import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit141',Path('docs/plany/gibrid/proverka/krugi141_143.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def bars():
    times=pd.date_range('2019-01-03 10:00',periods=18,freq='10min').append(pd.date_range('2019-01-03 17:30',periods=6,freq='10min'))
    r=np.r_[np.zeros(18),[.01,-.01,.02,-.02,.03,-.02]]
    return pd.DataFrame({'timestamp':times,'open':100*np.exp(-r),'close':100.,'high':200.,'low':50.,'volume':1.})


def test_exact_late_turnover_and_two_distinct_return_numerators():
    j=a.daily(bars(),'A').iloc[0]
    np.testing.assert_allclose(j[141],.25)
    np.testing.assert_allclose(j[142],.01/6,atol=1e-14)
    np.testing.assert_allclose(j[143],.11/600,atol=1e-14)


def test143_is_unweighted_absolute_return_over_cash_turnover():
    raw=bars();first=a.daily(raw,'A').iloc[0];raw['volume']*=100;second=a.daily(raw,'A').iloc[0]
    np.testing.assert_allclose(second[[141,142]],first[[141,142]])
    np.testing.assert_allclose(second[143],first[143]/100)


def test_coverage_zero_turnover_and_invalid_volume():
    raw=bars();assert a.daily(raw.iloc[:-3],'A').empty
    raw=bars();raw.loc[raw.timestamp.dt.hour.ge(17),'volume']=0;assert a.daily(raw,'A').empty
    raw=bars();raw.loc[0,'volume']=-1
    with pytest.raises(AssertionError):a.daily(raw,'A')


def J(tickers=12):
    dates=pd.date_range('2019-01-01',periods=6);p=pd.Series(1.,index=pd.MultiIndex.from_product([[f'T{i}' for i in range(tickers)],dates],names=['ticker','date']))
    p.loc[('T0',dates[-1])]=100.
    return p


def test_cross_section_center_precedes_clipping_and_division8():
    z=a.centered(J(),5)
    assert z.loc[('T0',pd.Timestamp('2019-01-06'))]==np.log(4)
    np.testing.assert_allclose(np.exp(z.max()/8),4**.125)
    assert a.centered(J(11),5).eq(0).all()


def test_future_J_does_not_change_prefix():
    source=J();other=source.copy();future=pd.Series([999.],index=pd.MultiIndex.from_tuples([('T0',pd.Timestamp('2019-02-01'))],names=['ticker','date']))
    changed=a.centered(pd.concat([other,future]).sort_index(),5).reindex(source.index)
    pd.testing.assert_series_equal(a.centered(source,5).reindex(source.index),changed)
