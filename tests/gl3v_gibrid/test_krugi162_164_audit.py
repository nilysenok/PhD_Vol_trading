from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit162',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi162_164.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def raw():
    index=pd.MultiIndex.from_product([list(range(17)),pd.date_range('2020-01-01',periods=90)],names=['ticker','date'])
    return index.to_frame(index=False).assign(rv=1.)


def test_previous_only_RV_scale_and_market_coverage():
    p=raw();day=pd.Timestamp('2020-02-15')
    p.loc[p.ticker.eq(0)&p.date.eq(day),'rv']=100.
    relative=a.normalized_rv(p)
    assert relative.loc[0,day]==100.
    assert relative.index.get_level_values('date').min()==pd.Timestamp('2020-02-02')
    assert a.normalized_rv(p.loc[p.ticker.lt(11)]).empty
    assert a.indicators(relative,162)[0].loc[day]==1.
    np.testing.assert_allclose(a.indicators(relative,163)[0].loc[day],np.log(8))


def test_duration_previous_five_available_excluding_current():
    dates=pd.date_range('2020-01-01',periods=10)
    index=pd.MultiIndex.from_product([['A'],dates],names=['ticker','date'])
    relative=pd.Series([5.,1.,5.,1.,1.,1.,1.,1.,1.,5.],index=index)
    duration=a.indicators(relative,164)['A']
    np.testing.assert_array_equal(duration,[0,0,1,0,0,0,0,0,0,0])


def test_missing_observations_excluded_and_incomplete_windows_allowed():
    dates=pd.date_range('2020-01-01',periods=30)
    index=pd.MultiIndex.from_product([['A'],dates],names=['ticker','date'])
    relative=pd.Series(np.r_[np.ones(29),5.],index=index)
    query=pd.DataFrame({'ticker':['A','A'],'date':[dates[-1],dates[-1]+pd.Timedelta(days=1)]})
    actual=a.historical_features(query,relative,162)
    assert actual[0]==0.
    np.testing.assert_allclose(actual[1],5*(1/22-1/30))
    single=relative.iloc[[-1]]
    np.testing.assert_array_equal(a.historical_features(query,single,162),[0.,0.])


def test_future_closed_sessions_do_not_change_past_features():
    p=raw();cut=pd.Timestamp('2020-02-15')
    query=pd.DataFrame({'ticker':[0,1],'date':[cut,cut]})
    altered=p.copy();altered.loc[altered.date.ge(cut),'rv']*=1e6
    for n in (162,163,164):
        np.testing.assert_array_equal(a.historical_features(query,a.normalized_rv(p),n),a.historical_features(query,a.normalized_rv(altered),n))
