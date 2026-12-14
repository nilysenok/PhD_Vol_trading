import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit168',Path('docs/plany/gibrid/proverka/krugi168_170.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def raw(rows):
    p=pd.DataFrame(rows,columns=['id','published','record','dps','cancel','ref']);p['known']=pd.to_datetime(p.published).dt.normalize()+pd.Timedelta(days=1)
    return p.assign(ticker='A',isin='ISIN',currency='RUB')


def test_first_change_repeat_cancel_and_two_empty_records():
    p=raw([('1','2019-01-01','2019-02-01','10','False','R'),('2','2019-01-03','2019-02-01','20','False','R'),('3','2019-01-04','2019-02-01','20','False','R'),('4','2019-01-05','2019-02-01','20','True','R'),('5','2019-01-06','2019-02-01','20','False','R'),('6','2019-01-07','','20','False','R'),('7','2019-01-08','','30','False','R')])
    x=a.prepare(p);np.testing.assert_array_equal(x.kind,[0,1,2,1,1,1,2]);np.testing.assert_array_equal(x.status,[2,2,2,0,2,1,1])


def test_last_publication_of_day_precedes_classification():
    p=raw([('1','2019-01-01 10:00','2019-02-01','10','False','R'),('2','2019-01-01 15:00','2019-02-01','20','False','R'),('3','2019-01-02 10:00','2019-02-01','20','False','R')])
    x=a.prepare(p);assert x.id.tolist()==['2','3'];assert x.kind.tolist()==[0,2]


def test170_does_not_cancel_earlier_message_retroactively():
    p=a.prepare(raw([('1','2019-01-01','2019-02-01','10','False','R'),('2','2019-01-03','2019-02-01','10','True','R')]))
    query=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2019-01-05'])})
    np.testing.assert_allclose(a.features(query,p,170),[[2**(-3/5),0,0]])
    assert a.features(query,p,169)[0,0]>0


def test_window_boundary_and_per_class_saturation():
    p=a.prepare(raw([('1','2019-01-01','2019-02-01','10','False','R1'),('2','2019-01-01','2019-02-01','10','False','R2'),('3','2019-01-02','2019-02-01','20','False','R1'),('4','2019-01-03','2019-02-01','20','False','R1')]))
    query=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2019-01-04'])});x=a.features(query,p,168)[0]
    assert x[0]==1 and x[2]==1 and x.sum()>2
    q=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2019-01-23','2019-01-24'])})
    simple=p.iloc[:1];np.testing.assert_allclose(a.features(q,simple,168)[:,0],[2**(-21/5),0])


def test170_allows_zero_cash_but_rejects_missing_or_expired_record():
    p=a.prepare(raw([('1','2019-01-01','2019-01-05','0','False','R1'),('2','2019-01-01','','10','False','R2'),('3','2019-01-01','2019-01-04','10','False','R3')]))
    query=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2019-01-05'])});np.testing.assert_allclose(a.features(query,p,170),[[2**(-3/5),0,0]])


def test_future_messages_do_not_change_past_features():
    p=raw([('1','2019-01-01','2019-02-01','10','False','R'),('2','2019-01-10','2019-02-01','20','True','R')]);q=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2019-01-05'])})
    for n in (168,169,170):np.testing.assert_array_equal(a.features(q,a.prepare(p),n),a.features(q,a.prepare(p.iloc[:1]),n))


def test_future_target_facts_in_other_papers_do_not_change_slopes():
    p=pd.MultiIndex.from_product([['A','B'],pd.date_range('2019-01-01',periods=8)],names=['ticker','date']).to_frame(index=False)
    p['tp']=p.date+pd.Timedelta(days=2);p['F']=1.;p['rv']=np.linspace(1.,2.,len(p));x=np.random.default_rng(42).uniform(size=(len(p),3))
    changed=p.copy();cut=pd.Timestamp('2019-01-06');changed.loc[changed.tp.ge(cut),'rv']=99.
    for k in (5,22,63):
        first,b=a.old.regression(p,x,k);other,b2=a.old.regression(changed,x,k);mask=p.date.le(cut)
        np.testing.assert_array_equal(first[mask],other[mask]);np.testing.assert_array_equal(b[mask],b2[mask]);np.testing.assert_array_equal(first[p.date.le('2019-01-03')],0.)
