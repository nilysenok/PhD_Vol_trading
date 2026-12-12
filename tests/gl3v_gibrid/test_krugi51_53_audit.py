"""Completed-weekend schedule, historical cells and strict maturity."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug51_53_core as author
from models_v2.gl3v.gibrid.krug51_calendar import project,scale,calendar
spec=importlib.util.spec_from_file_location('audit5153',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi51_53.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def sample():
    dates=pd.date_range('2019-01-01',periods=150)
    rows=pd.concat([pd.DataFrame(dict(ticker=str(i),date=dates,tp=dates+pd.Timedelta(days=1),rv=2.,A=1.,B=1.,f_harj=1.,period_tag='full')) for i in range(17)],ignore_index=True)
    prices=pd.concat([pd.DataFrame(dict(ticker=str(i),date=pd.date_range('2018-12-30',periods=160),close=200.)) for i in range(17)],ignore_index=True)
    events=pd.DataFrame(columns=['ticker','published','known','stop','dps','record','status','E1','E2'])
    history=frozenset(pd.date_range('2018-01-01','2019-06-30'))
    return rows,events,prices,history


@pytest.mark.parametrize('n',[51,52,53])
def test_independent_schedule_cells_and_forecast(n):
    p,e,prices,history=sample();actual=author.forecast(p,1,n,history,e,prices);expected=audit.forecast(p,1,n,e,prices,history)
    for rule in audit.RULES[n]:
        np.testing.assert_array_equal(actual['calendar_Q_'+rule],expected['calendar_Q_'+rule])
        np.testing.assert_array_equal(actual['calendar_all_'+rule],expected['calendar_all_'+rule])
        np.testing.assert_allclose(actual[f'H{n}_{rule}'],expected[f'H{n}_{rule}'],rtol=1e-12,atol=1e-14)


def test_current_sunday_not_a_completed_weekend():
    history=frozenset(pd.to_datetime(['2019-01-12','2019-01-13']))
    dates=pd.Series(pd.to_datetime(['2019-01-12','2019-01-13','2019-01-14']))
    q,mode=project(dates,5,1,history)
    np.testing.assert_array_equal(mode,[False,False,True])
    np.testing.assert_array_equal(q,pd.to_datetime(['2019-01-18','2019-01-18','2019-01-19']))


def test_n_completed_weekends_required():
    history=frozenset(pd.to_datetime(['2019-01-05','2019-01-06','2019-01-12','2019-01-13']))
    dates=pd.Series(pd.to_datetime(['2019-01-14']))
    assert project(dates,5,1,history)[1][0]
    assert project(dates,5,2,history)[1][0]
    assert not project(dates,5,4,history)[1][0]


@pytest.mark.parametrize('n',[51,52,53])
def test_future_calendar_targets_prices_and_statuses_do_not_change_past(n):
    p,e,prices,history=sample();cutoff=pd.Timestamp('2019-04-15')
    changed=p.copy();changed.loc[changed.tp.ge(cutoff),'rv']*=1000
    altered=prices.copy();altered.loc[altered.date.ge(cutoff),'close']*=3
    truncated=frozenset(d for d in history if d<cutoff)
    before=author.forecast(p,1,n,history,e,prices);after=author.forecast(changed,1,n,truncated,e,altered)
    mask=p.date.le(cutoff)
    for rule in audit.RULES[n]:
        for col in (f'H{n}_{rule}','calendar_Q_'+rule,'calendar_all_'+rule):np.testing.assert_array_equal(before.loc[mask,col],after.loc[mask,col])


@pytest.mark.parametrize('count,expected',[(169,1.),(170,1.5)])
def test_scale_minimum_and_known_shrinkage(count,expected):
    p=pd.DataFrame(dict(date=[pd.Timestamp('2019-01-01')]*count+[pd.Timestamp('2019-01-03')],tp=[pd.Timestamp('2019-01-02')]*count+[pd.Timestamp('2019-01-04')],rv=[2.]*(count+1)))
    k=scale(p,np.ones(len(p)),pd.Series([5.]*(count+1)))
    assert k[-1]==expected
    np.testing.assert_array_equal(k[:-1],1.)


def test_t2019_calendar_contains_validation_not_full_history():
    observed=calendar('T2019')
    expected=audit.calendar('T2019')
    assert min(observed).year==2018
    assert set(observed)==set(expected)
