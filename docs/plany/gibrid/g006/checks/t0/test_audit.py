import importlib.util
from pathlib import Path
import pandas as pd
import numpy as np

spec=importlib.util.spec_from_file_location('t0audit',Path(__file__).with_name('audit.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def raw():
    # Friday, weekend session, Monday absent for A, then Tuesday.
    return pd.DataFrame({'ticker':['A']*4+['B']*5,
        'date':pd.to_datetime(['2025-01-03','2025-01-04','2025-01-07','2025-01-08']+
                              ['2025-01-03','2025-01-04','2025-01-06','2025-01-07','2025-01-08']),
        'rv':[1.,0.,3.,5.,1.,2.,3.,4.,5.]})


def query():
    return pd.DataFrame(dict(ticker=['A','A'],date=pd.to_datetime(['2025-01-03','2025-01-04']),
        tp=pd.to_datetime(['2025-01-04','2025-01-07']),rv=[0.,3.]))


def test_zero_weekend_kept():
    z=a.axis_check(query(),raw(),1)
    assert z.tp_match.all() and z.rv_match.all()
    assert z.mean_match.all() and z.sum_match.all()


def test_union_is_different_from_individual():
    z=a.axis_check(query(),raw(),1,True)
    assert z.tp_match.tolist()==[True,False]
    assert z.target_present.tolist()==[True,False]


def test_missing_origin_never_dropped():
    q=query();q.loc[0,'date']=pd.Timestamp('2025-01-06')
    z=a.axis_check(q,raw(),1)
    assert len(z)==2 and not z.origin_present.iloc[0]


def test_future_deletion_retains_query_and_marks_gap():
    q=query();r=raw();r=r[r.date.le('2025-01-04')]
    z=a.axis_check(q,r,1)
    assert len(z)==2 and z.tp_match.iloc[0] and not z.suffix_present.iloc[1]


def test_point_is_not_window_and_constant_ambiguity():
    q=query().iloc[[0]].copy();q['tp']=pd.Timestamp('2025-01-07');q['rv']=3.
    z=a.axis_check(q,raw(),2)
    assert z.rv_match.all() and not z.mean_match.any() and z.sum_match.all()
    r=raw();r['rv']=2.;q['rv']=2.
    z=a.axis_check(q,r,2)
    assert z.rv_match.all() and z.mean_match.all() and not z.sum_match.any()


def test_splits_require_both_ends():
    q=pd.DataFrame(dict(ticker=['AFLT'],date=pd.to_datetime(['2018-12-30']),tp=pd.to_datetime(['2019-01-03']),rv=[1.]))
    z=pd.DataFrame(a.splits(q,'X','T2019',1))
    assert z.query("ticker=='AFLT' and split=='2018'").n.iloc[0]==0
