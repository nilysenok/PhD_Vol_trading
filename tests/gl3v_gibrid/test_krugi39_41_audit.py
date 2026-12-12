"""Recommendation dates, strict past price, weekday proxy and units."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug39_41_core import forecast
spec=importlib.util.spec_from_file_location('audit3941',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi39_41.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def sample():
    dates=pd.bdate_range('2021-01-01',periods=15)
    rows=pd.DataFrame(dict(ticker='VTBR',date=dates,tp=dates+pd.Timedelta(days=9),rv=.001,A=.001,B=.002,f_harj=.003))
    prices=pd.DataFrame(dict(ticker='VTBR',date=pd.bdate_range('2020-12-30',periods=20),close=200.))
    events=pd.DataFrame(dict(ticker=['VTBR'],published=pd.to_datetime(['2021-01-01']),known=pd.to_datetime(['2021-01-04']),dps=[7.],record=pd.to_datetime(['2021-01-08']),stop=pd.to_datetime(['2021-01-12'])))
    events['E1']=events.record;events['E2']=events.record-pd.offsets.BDay(1)
    return rows,events,prices


@pytest.mark.parametrize('n',[39,40,41])
def test_independent_weekday_forecasts(n):
    p,e,prices=sample();actual=forecast(p,1,n,e,prices);expected=audit.forecast(p,1,n,e,prices)
    for rule in audit.RULES[n]:np.testing.assert_allclose(actual[f'H{n}_{rule}'],expected[f'H{n}_{rule}'],rtol=0,atol=1e-14)


def test_vtbr_already_scaled_and_price_strictly_previous():
    p,e,prices=sample();result=forecast(p,1,39,e,prices)
    hit=result.date.eq('2021-01-06')
    np.testing.assert_allclose(result.loc[hit,'add_S'],(7/200)**2,rtol=0,atol=1e-14)
    assert result.price_date.lt(result.date).all()
    changed=prices.copy();changed.loc[changed.date.ge('2021-01-06'),'close']*=3
    altered=forecast(p,1,39,e,changed)
    np.testing.assert_array_equal(result.loc[result.date.le('2021-01-06'),'H39_S'],altered.loc[altered.date.le('2021-01-06'),'H39_S'])


def test_no_target_or_future_fact_dependence():
    p,e,prices=sample();before=forecast(p,1,40,e,prices)
    changed=p.copy();changed['tp']+=pd.Timedelta(days=999);changed['rv']*=1000
    after=forecast(changed,1,40,e,prices)
    for rule in audit.RULES[40]:np.testing.assert_array_equal(before[f'H40_{rule}'],after[f'H40_{rule}'])
    future=e.copy();future['known']=pd.Timestamp('2022-01-01');future['published']=future.known
    altered=forecast(p,1,39,future,prices)
    assert altered.add_S.eq(0).all()


def test_missing_active_price_refused():
    p,e,prices=sample();prices=prices.iloc[0:0]
    with pytest.raises(ValueError,match='Нет прошлой цены'):forecast(p,1,39,e,prices)


def test_cancelled_recommendation_not_removed_from_input():
    events,_=audit.inputs()
    selected=events.loc[events.ticker.eq('VTBR')&events.known.dt.year.eq(2021)]
    assert len(selected)==1 and selected.dps.iloc[0]==7.
