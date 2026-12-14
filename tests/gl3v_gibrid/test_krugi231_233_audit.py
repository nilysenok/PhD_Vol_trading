from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit231',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi231_233.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    frames=[]
    for tp in pd.date_range('2020-01-01',periods=3):
        frames.append(pd.DataFrame({'ticker':list(range(17)),'tp':tp,'f1':np.arange(1.,18.),'f5':np.arange(17.,0.,-1),'f22':1.,'r1':2*np.arange(1.,18.)}))
    return pd.concat(frames,ignore_index=True)


def test_exact_normalized_ranks_and_actual_RV_not_overwritten():
    p=sample();result=a.ranked(p,231);day=result.loc[result.tp.eq('2020-01-01')].sort_values('ticker')
    rank=(np.arange(1.,18.)-9)/8
    np.testing.assert_array_equal(day[['x1','x2','x3']].to_numpy(),np.column_stack([-rank,2*rank,rank]))
    result=a.ranked(p,233);day=result.loc[result.tp.eq('2020-01-01')].sort_values('ticker')
    np.testing.assert_allclose(day.x3,rank*np.log(2))
    np.testing.assert_array_equal(day.r1,2*np.arange(1.,18.))


def test_average_ties_and_full17_triples_before_ranking():
    p=sample();p[['f1','f5','f22']]=1.
    for n in (231,232,233):np.testing.assert_array_equal(a.ranked(p,n)[['x1','x2','x3']],np.zeros((51,3)))
    p=sample();p=p.drop(p.loc[p.tp.eq('2020-01-02')&p.ticker.eq(16)].index)
    result=a.ranked(p,231)
    assert len(result)==34 and not result.tp.eq('2020-01-02').any()


def test_missing_current_request_does_not_limit_history_or_drop_queries():
    h=a.ranked(sample(),231)
    query=pd.DataFrame({'ticker':[0,16],'date':pd.to_datetime(['2020-01-10','2020-01-01'])})
    result=a.triple.features(h,query)
    np.testing.assert_allclose(result[0],[1.,-2.,-1.])
    np.testing.assert_array_equal(result[1],[0.,0.,0.]);assert result.shape==(2,3)


def test_future_and_simultaneous_triples_do_not_change_today():
    p=sample();query=pd.DataFrame({'ticker':[0,16],'date':pd.Timestamp('2020-01-02')})
    changed=p.copy();mask=changed.tp.ge('2020-01-02')&changed.ticker.eq(0)
    changed.loc[mask,['f1','f5','r1']]*=100
    for n in (231,232,233):
        before=a.triple.features(a.ranked(p,n),query)
        after=a.triple.features(a.ranked(changed,n),query)
        np.testing.assert_array_equal(before,after)
