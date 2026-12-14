import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit87',Path('docs/plany/gibrid/proverka/krugi87_89.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_settlement_holiday_differs_from_weekday():
    record=pd.Timestamp('2022-02-24');origin=pd.Timestamp('2022-02-16')
    assert a.exdate(record,origin,True)==pd.Timestamp('2022-02-22')
    assert a.exdate(record,origin,False)==pd.Timestamp('2022-02-23')


def test_T1_regime_and_rollback():
    record=pd.Timestamp('2024-03-10')
    assert a.exdate(record,pd.Timestamp('2024-03-01'),True)==pd.Timestamp('2024-03-07')
    assert a.exdate(record,pd.Timestamp('2024-03-01'),False)==pd.Timestamp('2024-03-08')


def test_confirmation_changes_probability_only_when_known():
    dates=pd.Series(pd.to_datetime(['2024-03-01','2024-03-02','2024-03-03']))
    record=pd.Timestamp('2024-03-31')
    for rule in ('FF','SOON','LATE','RAMP'):
        value=a.probability(dates,record,pd.Timestamp('2024-03-03'),rule)
        changed=a.probability(dates,record,pd.Timestamp('2200-01-01'),rule)
        np.testing.assert_array_equal(value[:2],changed[:2]);assert value[-1]==1.


def test_nonlinear_units_and_bounds():
    y=np.array([.01,.05,.1]);V=np.array([.0001,.001,.02]);gross=y*y
    cap=a.amount(y,V,'CAP');root=a.amount(y,V,'ROOT');cross=a.amount(y,V,'CROSS')
    assert np.all(cap>=0) and np.all(root>=0)
    assert np.all(root<=gross) and np.all(cross>gross)
    np.testing.assert_allclose(a.amount(y*2,V*4,'ROOT'),root*4)
    np.testing.assert_allclose(a.amount(y*2,V*4,'CROSS'),cross*4)


def test_risk_removes_old_dividend_before_average(monkeypatch):
    p=pd.DataFrame({'ticker':['SBER'],'date':pd.to_datetime(['2024-03-01']),'tp':pd.to_datetime(['2024-03-04']),'rv':[.001],'f_harj':[.001],'B':[.001],'A':[.001]})
    monkeypatch.setattr(a.prev,'source',lambda period,h:p)
    monkeypatch.setattr(a,'inputs',lambda:(None,None))
    monkeypatch.setattr(a.lead.status,'forecast',lambda *args,**kwargs:pd.DataFrame({'H44_W75':[.006]}))
    def fixed(rows,h,n,events,prices):
        return {r:pd.DataFrame({f'H{n}_{r}':[.005+(n-83)*.001],'baseline_reference':[.006]}) for r in 'AGR'}
    monkeypatch.setattr(a.composite,'forecasts',fixed)
    a.risk.cache_clear()
    np.testing.assert_allclose(a.risk('synthetic',1),.002)
    a.risk.cache_clear()


def test_future_status_and_pg_do_not_change_early_addition(monkeypatch):
    dates=pd.to_datetime(['2022-02-14','2022-02-15','2022-02-16'])
    p=pd.DataFrame({'ticker':'SBER','date':dates,'tp':dates,'rv':.001,'A':.001,'B':.001,'f_harj':.001,'period_tag':'synthetic'})
    events=pd.DataFrame({'ticker':['SBER'],'published':pd.to_datetime(['2022-02-01']),'known':pd.to_datetime(['2022-02-01']),'record':pd.to_datetime(['2022-02-24']),'dps':[1.],'stop':pd.to_datetime(['2022-02-25']),'status':['утверждена'],'agm_known':pd.to_datetime(['2022-02-25'])})
    prices=pd.DataFrame({'ticker':'SBER','date':pd.date_range('2022-02-01','2022-02-17'),'close':20.})
    monkeypatch.setattr(a,'risk',lambda period,h:np.full(3,.001))
    monkeypatch.setattr(a.composite,'published_calendar',lambda period,h:pd.DataFrame({'Q':dates+pd.offsets.BDay(5)}))
    other=events.copy();other['status']='otkloneno';other['agm_known']=pd.Timestamp('2200-01-01')
    for n in (87,88,89):
        first=a.forecasts(p,5,n,events,prices);second=a.forecasts(p,5,n,other,prices)
        for rule in a.RULES[n]:np.testing.assert_array_equal(first[rule][f'H{n}_{rule}'],second[rule][f'H{n}_{rule}'])
