"""Short current forecasts must be unfiltered by future target outcomes."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug45_47_core as author
spec=importlib.util.spec_from_file_location('audit4547',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi45_47.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def sample(monkeypatch):
    dates=pd.bdate_range('2021-01-01',periods=15)
    rows=pd.concat([pd.DataFrame(dict(ticker=str(i),date=dates,tp=dates+pd.Timedelta(days=29),rv=.001,A=.001,B=.002,f_harj=.003,period_tag='full')) for i in range(17)],ignore_index=True)
    prices=pd.concat([pd.DataFrame(dict(ticker=str(i),date=pd.bdate_range('2020-12-30',periods=20),close=200.)) for i in range(17)],ignore_index=True)
    e=pd.DataFrame(dict(ticker=['0'],published=pd.to_datetime(['2021-01-01']),known=pd.to_datetime(['2021-01-04']),dps=[7.],record=pd.to_datetime(['2021-02-05']),stop=pd.to_datetime(['2021-01-07']),status=['утверждена']))
    e['E1']=e.record;e['E2']=e.record-pd.offsets.BDay(1)
    monkeypatch.setattr(author,'status_forecast',lambda p,h,n:audit.status.forecast(p,h,n,e,prices))
    sources={}
    for h in (1,5,22):
        x=rows[['ticker','date']].assign(harj=.001*(1+h/10))
        sources[h,True]=x
        sources[h,False]=x.assign(lg=.002,short=.25*x.harj+.75*.002)
    return rows,e,prices,sources


@pytest.mark.parametrize('n',[45,46,47])
def test_independent_current_transfer(n,monkeypatch):
    p,e,prices,sources=sample(monkeypatch)
    actual=author.forecast(p,22,n,sources);expected=audit.forecast(p,22,n,e,prices,sources)
    for rule in audit.RULES[n]:np.testing.assert_allclose(actual[f'H{n}_{rule}'],expected[f'H{n}_{rule}'],rtol=1e-12,atol=1e-14)


@pytest.mark.parametrize('h',[1,5])
def test_short_horizons_unchanged_and_dividend_added_once(h,monkeypatch):
    p,e,prices,sources=sample(monkeypatch)
    old=audit.status.forecast(p,h,44,e,prices)
    for n in (45,46,47):
        actual=author.forecast(p,h,n,sources)
        for rule in audit.RULES[n]:np.testing.assert_array_equal(actual[f'H{n}_{rule}'],old.H44_W75)


@pytest.mark.parametrize('n',[45,46,47])
def test_future_short_predictions_and_own_targets_irrelevant(n,monkeypatch):
    p,e,prices,sources=sample(monkeypatch);cutoff=p.date.iloc[8]
    changed=p.copy();changed['rv']*=1000;changed['tp']+=pd.Timedelta(days=999)
    altered={k:v.copy() for k,v in sources.items()}
    for v in altered.values():
        cols=[c for c in ('harj','lg','short') if c in v];v.loc[v.date.gt(cutoff),cols]*=3
    a=author.forecast(p,22,n,sources);b=author.forecast(changed,22,n,altered)
    for rule in audit.RULES[n]:np.testing.assert_array_equal(a.loc[p.date.le(cutoff),f'H{n}_{rule}'],b.loc[p.date.le(cutoff),f'H{n}_{rule}'])


def test_missing_short_key_is_error_not_prediction_signal(monkeypatch):
    p,e,prices,sources=sample(monkeypatch);sources[5,False]=sources[5,False].iloc[1:]
    with pytest.raises(ValueError,match='Нет текущего сырого h5'):author.forecast(p,22,45,sources)


def test_raw_short_exports_ignore_rv_and_tp_columns():
    for period in ('full','T2019','extended'):
        long=audit.raw(period,22,True)
        for h in (1,5):
            short=audit.raw(period,h)
            assert long[['ticker','date']].merge(short,on=['ticker','date'],how='left',validate='one_to_one').short.notna().all()


def test_author_raw_ignores_future_targets_even_when_zero(monkeypatch):
    p=pd.DataFrame(dict(ticker=['A','A'],date=pd.to_datetime(['2019-01-03','2019-01-04']),f=[1.,2.],rv=[1.,1.],tp=pd.to_datetime(['2019-01-04','2019-01-05'])))
    monkeypatch.setattr(author.chtenie,'zagruzit',lambda *args,**kwargs:(p.copy(),p.copy()))
    author.raw.cache_clear();before=author.raw('full',5).copy()
    p['rv']=[0.,-1.];p['tp']=pd.Timestamp('2099-01-01')
    author.raw.cache_clear();after=author.raw('full',5)
    pd.testing.assert_frame_equal(before,after)
    author.raw.cache_clear()
