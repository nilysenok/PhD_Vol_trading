import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug273_275 import flags
from models_v2.gl3v.gibrid.meetings_daily import timeline,checked


def test_weekend():
    p = pd.DataFrame(dict(ticker=['A','A','A','B'],date=pd.Timestamp('2019-05-10'),
                          PF=pd.to_datetime(['2019-05-17','2019-05-20','2019-05-21','2019-05-20'])))
    e = p.iloc[[0,3]].assign(code=['MEET','XMET'],plan=pd.Timestamp('2019-05-18'))
    np.testing.assert_array_equal(flags(p,e,273),np.eye(3)[[0,1,2,1]])
    np.testing.assert_array_equal(flags(p,e,274)[3],0.)
    np.testing.assert_array_equal(flags(p,e,275)[:3],0.)
    np.testing.assert_array_equal(flags(p,e.iloc[:0],273),0.)


def test_date_guards():
    with pytest.raises(ValueError):
        checked(2026)
    with pytest.raises(ValueError):
        timeline(None,'2026-02-04')


def test_mts_change():
    e = checked(2023)
    plan = timeline(e[e.ref=='798583'],'2023-05-20')
    assert plan.iloc[-1].plan==pd.Timestamp('2023-06-18')
    assert plan.iloc[-2].plan==pd.Timestamp('2023-06-21')


def test_calendar_types():
    from models_v2.gl3v.gibrid.krug273_275 import plans
    a = plans()
    for col in ('date','plan','known'):
        assert pd.api.types.is_datetime64_any_dtype(a[col])
    assert a.date.min()==pd.Timestamp('2015-05-06')
