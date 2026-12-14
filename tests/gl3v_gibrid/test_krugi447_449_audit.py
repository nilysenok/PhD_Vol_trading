"""Independent annual source seasonality and PIT publication tests."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit447',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi447_449.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def frame(rows):return pd.DataFrame(rows,columns=['ticker','known']).assign(known=lambda p:pd.to_datetime(p.known))
def queries():return pd.DataFrame({'ticker':['A','B'],'date':pd.to_datetime(['2020-05-01']*2)})
def test_366_day_phase_leap_and_year_wrap():
 p=a.phase(pd.to_datetime(['2019-02-28','2020-02-29','2019-03-01','2018-12-31','2017-01-01']));np.testing.assert_array_equal(p,[58,59,60,365,0])
 q=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2020-01-01'])});e=frame([('A','2019-12-31')]);x=a.seasonal(q,pd.to_datetime(['2020-01-01']),[e,e,e],448);np.testing.assert_allclose(x,[[6/7/5,6/7/5,6/7/3]],rtol=1e-12,atol=1e-14)

def test_three_distinct_pooling_formulas():
 q=queries();e=frame([('A','2018-06-01'),('B','2019-06-01')]);PF=pd.to_datetime(['2020-06-01']*2)
 for n in (447,448,449):
  x=a.seasonal(q,PF,[e,e,e],n)
  for j,years in enumerate([5,5,3]):
   globalmean=2/(17*years);expected=globalmean if n==447 else 1/years if n==448 else (1+globalmean)/(years+1)
   np.testing.assert_allclose(x[:,j],expected,rtol=1e-12,atol=1e-14)

def test_empty_years_count_and_incomplete_current_year_excluded():
 e=frame([('A','2014-06-01'),('A','2016-06-01'),('A','2020-01-01')]);q=queries();x=a.seasonal(q,pd.to_datetime(['2020-06-01']*2),[e,e,e],448)
 np.testing.assert_allclose(x[0],[1/5,1/5,0],rtol=1e-12,atol=1e-14)
 e2=pd.concat([e,frame([('A','2020-06-01'),('A','2021-06-01'),('A','2025-06-01')])]);np.testing.assert_array_equal(x,a.seasonal(q,pd.to_datetime(['2020-06-01']*2),[e2,e2,e2],448))

def test_no_history_zero_and_last_admitted_full_year2025():
 q=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2015-03-01','2017-03-01'])});e=frame([('A','2016-03-01')]);x=a.seasonal(q,pd.to_datetime(['2015-03-01','2017-03-01']),[e,e,e],448);assert not x[0].any() and x[1,2]==0
 q=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2027-01-01'])});e=frame([('A','2025-06-01'),('A','2026-06-01')]);x=a.seasonal(q,pd.to_datetime(['2027-06-01']),[e,e,e],448);np.testing.assert_allclose(x,[[1/11,1/11,1/9]],rtol=1e-12,atol=1e-14)

def test_triangular_weight_exact_seven_day_boundary():
 e=frame([('A','2019-06-01'),('A','2019-06-07'),('A','2019-06-08')]);q=queries();x=a.seasonal(q,pd.to_datetime(['2020-06-01']*2),[e,e,e],448);np.testing.assert_allclose(x[0],[8/7/5,8/7/5,8/7/3],rtol=1e-12,atol=1e-14)

def test_first_dvca_keeps_cancellations_missing_fields_and_latest_same_day():
 p=pd.DataFrame({'ticker':['A']*4,'isin':['I']*4,'ca_reference':['R','R','R','S'],'news_id':['1','2','3','4'],'publication_at_msk':['2016-01-01 10:00','2016-01-01 11:00','2017-01-01 10:00','2018-01-01 10:00'],'known_from_date_conservative':['2016-01-02','2016-01-02','2017-01-02','2018-01-02'],'dps':['','','10',''],'is_ca_cancelled_by_this_notice':['True','True','False','True']})
 out=a.first_dvca(p);assert len(out)==2;assert out.known.tolist()==list(pd.to_datetime(['2016-01-02','2018-01-02']))
 bad=p.copy();bad.loc[0,'known_from_date_conservative']='2016-01-01'
 with pytest.raises(AssertionError):a.first_dvca(bad)

def test_first_meeting_plan_never_chosen_by_future_outcome():
 r=pd.DataFrame({'code':['MEET']*4,'ticker':['A']*4,'ref':['R']*4,'isin':['I']*4,'id':['1','2','3','4'],'time':['2018-01-01 10:00','2018-01-01 11:00','2018-01-02 10:00','2018-01-03 10:00'],'known':pd.to_datetime(['2018-01-02','2018-01-02','2018-01-03','2018-01-04']),'status':['plan','cancel','plan','cancel'],'plan':pd.to_datetime(['2018-03-01']*4)})
 e=a.meetings.news_events(r,279);assert len(e)==1 and e.id.iloc[0]=='3'


def test_fixed_queries_unchanged_under_future_deletion():
 q=queries();PF=pd.to_datetime(['2020-06-01']*2);e=frame([('A','2019-06-01'),('A','2020-06-01'),('A','2021-06-01')]);past=e.loc[e.known.lt('2020-01-01')]
 for n in (447,448,449):np.testing.assert_array_equal(a.seasonal(q,PF,[e,e,e],n),a.seasonal(q,PF,[past,past,past],n))

def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Wait for individual REZ'):a.forecasts('full',1,447)
