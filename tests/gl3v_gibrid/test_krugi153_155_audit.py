"""Causal maturity, calendar ageing and leave-one-paper-out correction."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit153',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi153_155.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def history():
 return pd.DataFrame({'ticker':['A','A','A'],'date':pd.to_datetime(['2019-12-30','2019-12-31','2020-01-30']),
 'tp':pd.to_datetime(['2020-01-01','2020-01-02','2020-02-01']),'rv':[2.,.5,8.],'M':[1.]*3,'L':[1.]*3,'D':[0.]*3})


def test_calendar_decay_hand_case_and_strict_boundary():
 h=history().iloc[:1];q=pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-04'])})
 for n,b in [(153,63),(154,22)]:
  U=a.extra(h,q,n,5);weight=2**(-3/b)
  expected=((5+2*weight)/(5+weight))/(7/6)
  np.testing.assert_allclose(U,[1.,expected,1.],rtol=1e-14)


def test_future_deletion_preserves_fixed_queries():
 h=history();q=pd.DataFrame({'ticker':['A','B'],'date':pd.to_datetime(['2020-01-02','2020-01-02'])})
 changed=h.copy();changed.loc[changed.tp.ge('2020-01-02'),'rv']*=1e6
 dropped=h.loc[h.tp.lt('2020-01-02')]
 for n in (153,154,155):
  for k in (5,22,63):
   np.testing.assert_array_equal(a.extra(h,q,n,k),a.extra(changed,q,n,k))
   np.testing.assert_array_equal(a.extra(h,q,n,k),a.extra(dropped,q,n,k))


def peers():
 return pd.DataFrame({'ticker':[f'S{i}' for i in range(13)],'date':pd.Timestamp('2019-12-31'),'tp':pd.Timestamp('2020-01-01'),
 'rv':[8.]+[.125]*12,'M':1.,'L':1.,'D':0.})


def test_twelve_other_papers_and_no_second_clip():
 h=peers();x=a.errors(h,True);assert x[0]==64.
 q=pd.DataFrame({'ticker':['S0'],'date':[pd.Timestamp('2020-01-02')]})
 weight=2**(-1/22);expected=((5+64*weight)/(5+weight))/((5+64)/6)
 np.testing.assert_allclose(a.extra(h,q,155,5),[expected],rtol=1e-14)
 assert np.isnan(a.errors(h.iloc[:-1],True)).all()
 np.testing.assert_array_equal(a.extra(h.iloc[:-1],q,155,5),[1.])


def test_peer_median_excludes_self_and_duplicate_papers_are_not_coverage():
 h=peers();h['rv']=np.arange(1,14)/2
 np.testing.assert_allclose(a.errors(h,True)[-1],6.5/3.25)
 duplicated=pd.concat([h,h.iloc[[0]]],ignore_index=True)
 with pytest.raises(ValueError):a.errors(duplicated,True)


def test_no_current_h1_forecast_needed():
 h=history();q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-03')]})
 assert not h.date.eq(q.date.iloc[0]).any()
 assert a.extra(h,q,154,5)[0]!=1.


def test_relative_future_peer_mutation_and_deletion():
 h=peers();future=peers();future['tp']=pd.Timestamp('2020-03-01');future['date']=pd.Timestamp('2020-02-28')
 allrows=pd.concat([h,future],ignore_index=True)
 q=pd.DataFrame({'ticker':['S0'],'date':[pd.Timestamp('2020-01-02')]})
 changed=allrows.copy();changed.loc[changed.tp.ge(q.date.iloc[0]),'rv']=np.arange(13)+100
 np.testing.assert_array_equal(a.extra(allrows,q,155,5),a.extra(changed,q,155,5))
 np.testing.assert_array_equal(a.extra(allrows,q,155,5),a.extra(h,q,155,5))
