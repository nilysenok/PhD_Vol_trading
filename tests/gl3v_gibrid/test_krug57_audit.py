"""Published-pool coverage and diagnostic-only hull relaxation."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug57 as author
from models_v2.gl3v.gibrid.planki_g004 import summary


def fake_pool(monkeypatch,bad=None):
    p=pd.DataFrame(dict(ticker=['A'],date=pd.to_datetime(['2019-01-03']),tp=pd.to_datetime(['2019-01-04']),rv=[1.]))
    def read_csv(path):
        n=int(Path(path).parent.name.split('_')[1])
        return pd.DataFrame({'pravilo':['H36'] if n==36 else [f'H{n}_{c}' for c in ('A','B','C')]})
    def read_parquet(path,columns):
        q=p.copy()
        for col in columns:
            if col not in q:q[col]=0. if col.startswith('risk_floor_') else 1.
        if 'H36' in q:
            if bad=='missing':q['H36']=np.nan
            if bad=='target':q['rv']=2.
        return q[columns]
    monkeypatch.setattr(author.pd,'read_csv',read_csv)
    monkeypatch.setattr(author.pd,'read_parquet',read_parquet)
    return p


def test_exact_58_components_and_six_optional_floors(monkeypatch):
    p=fake_pool(monkeypatch);pool,floors=author.saved_pool(p,'full',1)
    assert pool.shape==(1,58) and len(floors)==6
    np.testing.assert_array_equal(pool,1.)
    np.testing.assert_array_equal(np.column_stack(floors),0.)


@pytest.mark.parametrize('bad',['missing','target'])
def test_missing_forecast_or_changed_target_is_not_dropped(bad,monkeypatch):
    p=fake_pool(monkeypatch,bad)
    with pytest.raises(ValueError):author.saved_pool(p,'full',1)


def test_plus_and_floor_are_true_supersets(monkeypatch):
    p=pd.DataFrame(dict(ticker=['A','B'],date=pd.to_datetime(['2019-01-03','2019-01-03'])))
    monkeypatch.setattr(author,'saved_pool',lambda *args:(np.array([[1.,2.],[2.,4.]]),[np.array([0.,10.])]*6))
    monkeypatch.setattr(author,'maximum_addition',lambda *args:(np.array([1.,2.]),[]))
    monkeypatch.setattr(author,'vertices',lambda *args:p.assign(extra=[3.,5.]))
    result=list(author.bounds(p,'full',1))
    for i,high in enumerate(([2.,4.],[4.,7.],[4.,12.])):
        np.testing.assert_array_equal(result[i][1],[1.,2.]);np.testing.assert_array_equal(result[i][2],high)


def test_oracle_diagnostic_cannot_enter_gate_summary():
    with pytest.raises(ValueError,match='Нет прогнозов'):list(summary(57))
