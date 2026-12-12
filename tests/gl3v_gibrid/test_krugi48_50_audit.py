"""Strict stress boundaries and no duplicate inherited dividend term."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug48_50_core as author
spec=importlib.util.spec_from_file_location('audit4850',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi48_50.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def sample(monkeypatch):
    dates=pd.bdate_range('2021-01-04',periods=3)
    rows=pd.concat([pd.DataFrame(dict(ticker=str(i),date=dates,tp=dates+pd.Timedelta(days=29),rv=1.,A=1.,B=1.,f_harj=1.,period_tag='full')) for i in range(20)],ignore_index=True)
    prices=pd.concat([pd.DataFrame(dict(ticker=str(i),date=pd.bdate_range('2020-12-30',periods=10),close=200.)) for i in range(20)],ignore_index=True)
    e=pd.DataFrame(columns=['ticker','published','known','stop','dps','record','status','E1','E2'])
    monkeypatch.setattr(author,'status_forecast',lambda p,h,n:audit.lead.status.forecast(p,h,n,e,prices))
    sources={}
    for h in (1,5,22):
        x=rows[['ticker','date']].assign(harj=1.5 if h==5 else 1.)
        sources[h,True]=x;sources[h,False]=x.assign(lg=1.,short=1.5 if h==5 else 1.)
    return rows,e,prices,sources


@pytest.mark.parametrize('n',[48,49,50])
def test_independent_stress_formula(n,monkeypatch):
    p,e,prices,sources=sample(monkeypatch)
    actual=author.forecast(p,22,n,sources);expected=audit.forecast(p,22,n,e,prices,sources)
    for rule in audit.RULES[n]:np.testing.assert_allclose(actual[f'H{n}_{rule}'],expected[f'H{n}_{rule}'],rtol=0,atol=1e-14)


@pytest.mark.parametrize('rule,threshold',[('R125',1.25),('R150',1.5),('R200',2.)])
def test_ratio_threshold_is_strict(rule,threshold,monkeypatch):
    p,e,prices,sources=sample(monkeypatch);sources[5,False]['short']=threshold
    result=author.forecast(p,22,48,sources)
    np.testing.assert_array_equal(result['H48_'+rule],1.)


@pytest.mark.parametrize('rule,count',[('B50',10),('B75',15),('B90',18)])
def test_breadth_threshold_is_strict(rule,count,monkeypatch):
    p,e,prices,sources=sample(monkeypatch)
    sources[5,True]['harj']=np.where(sources[5,True].ticker.astype(int)<count,2.,.5)
    result=author.forecast(p,22,49,sources)
    np.testing.assert_array_equal(result['H49_'+rule],1.)


def test_stress_cap_is_two_and_other_horizons_unchanged(monkeypatch):
    p,e,prices,sources=sample(monkeypatch);sources[5,True]['harj']=100.
    result=author.forecast(p,22,50,sources)
    for rule in audit.RULES[50]:np.testing.assert_array_equal(result['H50_'+rule],2.)
    for n in (48,49,50):
        for h in (1,5):
            result=author.forecast(p,h,n,sources)
            for rule in audit.RULES[n]:np.testing.assert_array_equal(result[f'H{n}_{rule}'],1.)


def test_dividend_is_added_once_and_reference_includes_it(monkeypatch):
    p,e,prices,sources=sample(monkeypatch)
    original=author.status_forecast
    monkeypatch.setattr(author,'status_forecast',lambda p,h,n:original(p,h,n).assign(add_W75=.1))
    sources[5,False]['short']=1.
    result=author.forecast(p,22,48,sources)
    np.testing.assert_array_equal(result.baseline_reference,1.1)
    for rule in audit.RULES[48]:np.testing.assert_array_equal(result['H48_'+rule],1.1)


def test_target_dates_and_values_do_not_drive_switch(monkeypatch):
    p,e,prices,sources=sample(monkeypatch);other=p.copy();other.rv*=1000;other.tp+=pd.Timedelta(days=999)
    for n in (48,49,50):
        a=author.forecast(p,22,n,sources);b=author.forecast(other,22,n,sources)
        for rule in audit.RULES[n]:np.testing.assert_array_equal(a[f'H{n}_{rule}'],b[f'H{n}_{rule}'])
