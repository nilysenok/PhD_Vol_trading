import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit93',Path('docs/plany/gibrid/proverka/krugi93_95.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def frame(signals):
    p=pd.MultiIndex.from_product([[f'T{i}' for i in range(12)],pd.date_range('2019-01-03',periods=len(signals))],names=['ticker','tp']).to_frame(index=False)
    p['date']=p.tp-pd.Timedelta(days=1);p['P']=1.;p['rv']=p.tp.map(dict(zip(pd.date_range('2019-01-03',periods=len(signals)),np.exp(signals))))
    return p


def test_log_after_mean_not_mean_of_logs():
    p=frame([0]);p['rv']=np.linspace(.5,1.5,12)
    np.testing.assert_allclose(a.observations(p),0.,atol=1e-14)


def test_duplicate_paper_fact_rejected():
    p=frame([0]);p=pd.concat([p,p.iloc[:1]],ignore_index=True)
    with pytest.raises(AssertionError):a.observations(p)


def test_paper_count_and_clipping():
    p=frame([10]);np.testing.assert_allclose(a.observations(p),np.log(4))
    assert a.observations(p.iloc[:-1]).empty


def test_maturity_and_unfilled_gaps():
    history=pd.Series([np.log(4),-np.log(4)],index=pd.to_datetime(['2019-01-04','2019-01-07']))
    dates=pd.Series(pd.to_datetime(['2019-01-04','2019-01-05','2019-01-07','2019-01-08']))
    m,count=a.transfer(dates,history,1)
    np.testing.assert_allclose(m,[1.,2.,2.,.5]);np.testing.assert_array_equal(count,[0,1,1,2])
    np.testing.assert_array_equal(a.transfer(dates,history,5)[0],1.)


def test_future_facts_do_not_change_past():
    history=pd.Series([.1,.2,.3,.4],index=pd.date_range('2019-01-01',periods=4));cut=pd.Timestamp('2019-01-03')
    other=history.copy();other.loc[other.index>=cut]=1.3
    dates=pd.Series(pd.date_range('2019-01-01',cut))
    for N in (1,5,22):np.testing.assert_array_equal(a.transfer(dates,history,N)[0],a.transfer(dates,other,N)[0])


def test_lead_mapping_and_strict_consensus(monkeypatch):
    records={1:frame([.2,.2,0.,-.2]),5:frame([.5,-.5,.5,-.5]),22:frame([.8,.8,.8,-.8])}
    monkeypatch.setattr(a.pool,'source',lambda period,h:records[h]);a.series.cache_clear()
    np.testing.assert_allclose(a.series('synthetic',94,1),[.5,-.5,.5,-.5])
    np.testing.assert_allclose(a.series('synthetic',94,22),[.2,.2,0.,-.2],atol=1e-14)
    np.testing.assert_allclose(a.series('synthetic',95,1),[.5,0.,0.,-.5],atol=1e-14)
    a.series.cache_clear()
