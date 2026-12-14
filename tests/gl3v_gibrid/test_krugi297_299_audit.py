"""State masks, plan counts, inclusive ages and future-news invariance."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit297',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi297_299.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def records():
 return pd.DataFrame([dict(ticker='A',isin='A',ref='1',id=str(i),time=d+'T12:00:00',known=pd.Timestamp(d),plan=pd.Timestamp('2020-07-01'),code='MEET',status=status) for i,d,status in [(1,'2020-06-01','plan'),(2,'2020-06-02','plan'),(3,'2020-06-03','cancel')]])

def query(date='2020-06-02',states=tuple(range(8))):return pd.DataFrame({'ticker':['A']*len(states),'date':[pd.Timestamp(date)]*len(states),'state':states})

def test_three_state_masks_independent_or_joint():
 for n,mask in [(297,[0,1,0,1,0,1,0,1]),(298,[0,0,1,1,0,0,1,1]),(299,[0,0,0,1,0,0,0,1])]:
  x=a.features(query(),records(),n)
  np.testing.assert_allclose(x[:,0],np.log(3)*np.asarray(mask));np.testing.assert_array_equal(x[:,1:],np.zeros((8,2)))

def test_union_plan_counts_before_log_and_cancellation_excluded():
 r=records();x=a.features(query('2020-06-03',(3,)),r,299)
 np.testing.assert_allclose(x,[[np.log(3),0,0]])
 assert x[0,0]!=2*np.log(2)

def test_duplicate_known_uses_latest_numeric_id_before_classification():
 r=records().iloc[:1].copy();r.id='9'
 later=r.copy();later.id='10';later.status='cancel'
 np.testing.assert_array_equal(a.features(query('2020-06-01',(3,)),pd.concat([r,later],ignore_index=True),297),np.zeros((1,3)))

def test_inclusive_windows_and_fixed_query_future_drop():
 r=records().iloc[:1]
 for age,col in [(0,0),(2,0),(3,1),(7,1),(8,2),(21,2)]:
  q=query((pd.Timestamp('2020-06-01')+pd.Timedelta(days=age)).strftime('%Y-%m-%d'),(3,));expected=np.zeros((1,3));expected[0,col]=np.log(2)
  np.testing.assert_array_equal(a.features(q,r,299),expected)
 q=query('2020-06-01',(3,))
 for n in (297,298,299):np.testing.assert_array_equal(a.features(q,records(),n),a.features(q,records().iloc[:1],n))

def test_source_gate_precedes_real_input_reads():
 assert not a.old.old.APPROVED
 with pytest.raises(AssertionError,match='Real audit must wait'):a.forecasts('full',1,297)
