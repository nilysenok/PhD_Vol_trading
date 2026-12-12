"""Outcomes become observable at release date, never retrospectively."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug42_44_core import forecast,probability
spec=importlib.util.spec_from_file_location('audit4244',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi42_44.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def sample():
    dates=pd.bdate_range('2021-01-01',periods=15)
    rows=pd.DataFrame(dict(ticker='VTBR',date=dates,tp=dates+pd.Timedelta(days=9),rv=.001,A=.001,B=.002,f_harj=.003))
    prices=pd.DataFrame(dict(ticker='VTBR',date=pd.bdate_range('2020-12-30',periods=20),close=200.))
    events=pd.DataFrame(dict(ticker=['VTBR'],published=pd.to_datetime(['2021-01-01']),known=pd.to_datetime(['2021-01-04']),dps=[7.],record=pd.to_datetime(['2021-01-08']),stop=pd.to_datetime(['2021-01-07']),status=['утверждена']))
    events['E1']=events.record;events['E2']=events.record-pd.offsets.BDay(1)
    return rows,events,prices


@pytest.mark.parametrize('n',[42,43,44])
def test_independent_status_and_probability(n):
    p,e,prices=sample();before=forecast(p,1,n,e,prices);expected=audit.forecast(p,1,n,e,prices)
    for rule in audit.RULES[n]:np.testing.assert_allclose(before[f'H{n}_{rule}'],expected[f'H{n}_{rule}'],rtol=0,atol=1e-14)


@pytest.mark.parametrize('n',[42,43,44])
def test_future_status_change_has_no_early_effect(n):
    p,e,prices=sample();changed=e.copy();changed['status']='otkloneno'
    before=forecast(p,1,n,e,prices);after=forecast(p,1,n,changed,prices)
    mask=p.date.lt(e.stop.iloc[0])
    for rule in audit.RULES[n]:np.testing.assert_array_equal(before.loc[mask,f'H{n}_{rule}'],after.loc[mask,f'H{n}_{rule}'])


def test_known_approval_continues_rejected_stops():
    p,e,prices=sample();e['stop']=pd.Timestamp('2021-01-06')
    approved=forecast(p,1,44,e,prices)
    e['status']='pereneseno';rejected=forecast(p,1,44,e,prices)
    hit=p.date.eq('2021-01-06')
    np.testing.assert_allclose(approved.loc[hit,'add_W50'],(7/200)**2,rtol=0,atol=1e-14)
    assert rejected.loc[hit,'add_W50'].eq(0).all()


def test_probability_counts_all_known_statuses_only():
    p,e,_=sample();e=pd.concat([e,e.assign(published=pd.Timestamp('2020-12-30'),known=pd.Timestamp('2020-12-30'),stop=pd.Timestamp('2020-12-31'),status='otkloneno')],ignore_index=True)
    prior=probability(p,e)
    np.testing.assert_array_equal(prior[p.date.lt('2021-01-07')],1/3)
    np.testing.assert_array_equal(prior[p.date.ge('2021-01-07')],.5)


def test_original_target_dates_unused():
    p,e,prices=sample();other=p.copy();other['tp']+=pd.Timedelta(days=999);other['rv']*=1000
    before=forecast(p,1,43,e,prices);after=forecast(other,1,43,e,prices)
    for rule in audit.RULES[43]:np.testing.assert_array_equal(before[f'H43_{rule}'],after[f'H43_{rule}'])
