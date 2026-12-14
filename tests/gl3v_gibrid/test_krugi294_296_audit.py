from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit294',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi294_296.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def sample():
    p=pd.DataFrame({'id':['1','2','3','4','5','6'],
        'known':pd.to_datetime(['2020-01-01','2020-01-05','2020-01-22','2020-01-23','2020-02-20','2020-02-21']),
        'plan':pd.to_datetime(['2020-03-01','2020-03-02','2020-03-02','2020-03-02','2020-03-02','2020-03-03'])})
    p['time']=[(d-pd.Timedelta(days=1)).isoformat() for d in p.known]
    return p.assign(ticker='A',isin='ISIN',ref='REF',code='MEET',status='plan')


def test_changed_and_density_boundary21_and_sparse():
    p=sample()
    assert a.update_events(p,294).id.tolist()==['2','6']
    #Jan22 counts Jan1 at exactly21 days and Jan5; Jan23 countsJan5/Jan22.
    assert a.update_events(p,295).id.tolist()==['3','4']
    assert a.update_events(p,296).id.tolist()==['5']
    #Future updates cannot change historical classification.
    for n in (294,295,296):
        result=a.update_events(p,n);earlier=a.update_events(p.iloc[:-1],n)
        assert result.loc[result.known.lt('2020-02-21'),'id'].tolist()==earlier.id.tolist()


def test_same_known_dedup_and_distinct_ref_no_previous_signal():
    p=sample().iloc[:1].copy();other=p.copy();other['id']='9';other['plan']=pd.Timestamp('2020-03-05')
    distinct=p.copy();distinct['id']='10';distinct['ref']='OTHER'
    together=pd.concat([p,other,distinct],ignore_index=True)
    for n in (294,295,296):assert a.update_events(together,n).empty
    q=pd.DataFrame({'ticker':['A']*4,'date':pd.to_datetime(['2020-01-04','2020-01-05','2020-01-08','2020-01-27'])})
    x=a.update_features(q,a.update_events(sample(),294))
    expected=np.zeros((4,3));expected[1,0]=expected[2,1]=np.log(2)
    np.testing.assert_array_equal(x,expected)
