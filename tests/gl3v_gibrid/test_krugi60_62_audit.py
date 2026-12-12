"""Query/history separation and maturity before the observation window."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug60_62_core as author
spec=importlib.util.spec_from_file_location('audit6062',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi60_62.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
NAMES=['a','b','c','d']


def sample():
    q=pd.DataFrame(dict(ticker=['A','A'],date=pd.to_datetime(['2019-01-08','2019-02-01']),a=[1.,2.],b=[2.,3.],c=[3.,4.],d=[4.,5.]))
    hist=pd.DataFrame(dict(ticker=['A']*7,date=pd.date_range('2019-01-01',periods=7),tp=pd.to_datetime(['2019-01-02','2019-01-03','2019-01-04','2019-01-05','2019-01-06','2019-01-07','2019-01-30']),rv=[1.,2.,3.,1.,2.,3.,100.],a=[1.]*7,b=[2.]*7,c=[3.]*7,d=[4.]*7))
    return q,hist


@pytest.mark.parametrize('n',[60,61,62])
def test_independent_rolling_asof_matches_prefix_engine(n):
    q,h=sample();a,d,w=author.predict(q,h,NAMES,5,n,True);b,e,v=audit.predict(q,h,NAMES,5,n,True)
    np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-13)
    np.testing.assert_allclose(w,v,rtol=1e-12,atol=1e-13)
    np.testing.assert_array_equal(d['history_count'],[5,5])


@pytest.mark.parametrize('n',[60,61,62])
def test_fixed_full_queries_with_future_history_removed(n):
    q,h=sample();before,d=author.predict(q,h,NAMES,5,n)
    dropped=h.loc[h.tp.lt('2019-01-08')].copy()
    after,_=author.predict(q,dropped,NAMES,5,n)
    assert before[0]==after[0]
    prefix,_=author.predict(q.iloc[:1],h,NAMES,5,n)
    assert before[0]==prefix[0]
    changed=h.copy();changed.loc[changed.tp.ge('2019-01-08'),'rv']*=1000
    mutated,_=author.predict(q,changed,NAMES,5,n)
    assert before[0]==mutated[0]


@pytest.mark.parametrize('n',[60,61,62])
def test_current_target_date_not_mature_even_in_multiquery_batch(n):
    q,h=sample();h=h.iloc[:1].copy();h['tp']=pd.Timestamp('2019-01-08')
    result,d=author.predict(q,h,NAMES,5,n)
    assert d['history_count'][0]==0
    assert result[0]==2.5


def test_query_labels_rejected_and_missing_member_not_dropped():
    q,h=sample()
    for key in ('rv','tp'):
        bad=q.assign(**{key:1.})
        with pytest.raises(ValueError):author.predict(bad,h,NAMES,5,60)
    q.loc[0,'a']=np.nan
    with pytest.raises(ValueError):author.predict(q,h,NAMES,5,60)


def test_exact_wins_are_shared_and_cold_start_uniform():
    q,h=sample();h=h.iloc[:1].copy();h[['a','b','c','d']]=[1.,1.,2.,2.]
    _,d,w=author.predict(q.iloc[:1],h,NAMES,5,61,True)
    np.testing.assert_allclose(w,[[.3,.3,.2,.2]],rtol=0,atol=1e-14)
    for n in (60,61,62):
        value,diagnostic,weight=author.predict(q.iloc[:1],h.iloc[:0],NAMES,5,n,True)
        np.testing.assert_array_equal(weight,[[.25]*4]);assert value[0]==2.5 and diagnostic['history_count'][0]==0


def test_rank_equal_current_forecasts_get_equal_weights():
    q,h=sample();q=q.iloc[:1].copy();q[['a','b','c','d']]=[2.,2.,2.,16.]
    _,_,w=author.predict(q,h,NAMES,5,62,True)
    assert w[0,0]==w[0,1]==w[0,2]
    np.testing.assert_allclose(w.sum(),1,rtol=0,atol=1e-14)


@pytest.mark.parametrize('n',[60,61,62])
def test_history_tp_date_sort_is_independent_of_input_order(n):
    q,h=sample();before,_=author.predict(q,h,NAMES,5,n)
    after,_=author.predict(q,h.sample(frac=1,random_state=42),NAMES,5,n)
    np.testing.assert_array_equal(before,after)
