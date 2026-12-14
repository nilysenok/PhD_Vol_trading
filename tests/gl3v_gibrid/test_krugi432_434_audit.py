"""Independent full-date mass labels and original-origin states, K435–437."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit432',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi432_434.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
U=tuple(str(i) for i in range(17))
def sample():
 rows=[]
 for day,count in zip(pd.date_range('2020-01-10',periods=4),(5,6,1,0)):
  for i,ticker in enumerate(U):rows.append(dict(ticker=ticker,date=day-pd.Timedelta(days=1),tp=day,rv=4. if i<count else 1.,H152_P22=1.))
 return pd.DataFrame(rows)

def test_five_six_and_z_four_boundary_labels():
 p=sample();panel=a.full_panel(p,U);fit=a.training(p,panel)
 first=fit.loc[fit.tp.eq('2020-01-10')];six=fit.loc[fit.tp.eq('2020-01-11')]
 assert first.prob_target.sum()==0 and first.size_target.sum()==0
 np.testing.assert_array_equal(first.normal_target,first.rv)
 assert six.prob_target.sum()==6 and six.size_target.sum()==18
 np.testing.assert_array_equal(six.normal_target,1.)
 assert (six.loc[six.rv.eq(4),'size_target']==3).all()

def test_states_source_dates_strict_complete_previous_u():
 panel=a.full_panel(sample(),U)
 q=pd.DataFrame({'ticker':['0','0','16','0','16','0'],'date':pd.to_datetime(['2020-01-10','2020-01-11','2020-01-11','2020-01-12','2020-01-12','2020-01-13'])})
 g,date=a.groups(q,panel);np.testing.assert_array_equal(g,[8,5,4,7,6,3])
 assert np.isnat(date[0]);np.testing.assert_array_equal(date[1:3],np.array(['2020-01-10']*2,dtype='datetime64[ns]'))
 assert date[-1]==np.datetime64('2020-01-12')
 late=pd.DataFrame({'ticker':['0'],'date':pd.to_datetime(['2020-02-01'])});gg,dd=a.groups(late,panel.iloc[:2]);assert gg[0]==7 and dd[0]==np.datetime64('2020-01-11')
 fit=a.training(sample(),panel)
 #State of the forecast targeting Jan11 is frozen on its origin Jan10.
 np.testing.assert_array_equal(fit.loc[fit.tp.eq('2020-01-11'),'group'],8)

def test_incomplete_date_never_trains_and_query_grid_stays_fixed():
 p=sample();incomplete=p.loc[~(p.ticker.eq('16')&p.tp.eq('2020-01-11'))].copy()
 panel=a.full_panel(incomplete,U);fit=a.training(incomplete,panel)
 assert pd.Timestamp('2020-01-11') not in panel.index and not fit.tp.eq('2020-01-11').any()
 assert len(fit)==17*3
 q=pd.DataFrame({'ticker':['0','16'],'date':pd.to_datetime(['2020-01-12']*2)})
 g,date=a.groups(q,panel);np.testing.assert_array_equal(g,[5,4]);np.testing.assert_array_equal(date,np.array(['2020-01-10']*2,dtype='datetime64[ns]'))
 assert len(g)==len(q)==2


def test_pooled_future_mutation_and_drop_leave_fixed_queries_unchanged():
 p=sample();q=pd.DataFrame({'ticker':['0','16'],'date':pd.to_datetime(['2020-01-12']*2)})
 panel=a.full_panel(p,U);fit=a.training(p,panel);g,_=a.groups(q,panel)
 changed=p.copy();changed.loc[changed.tp.ge('2020-01-12'),'rv']=1e10
 panel2=a.full_panel(changed,U);fit2=a.training(changed,panel2);g2,_=a.groups(q,panel2)
 np.testing.assert_array_equal(g,g2)
 drop=p.loc[p.tp.lt('2020-01-12')].copy();pd0=a.full_panel(drop,U);fd=a.training(drop,pd0);gd,_=a.groups(q,pd0)
 for k in (5,22,63):
  first=a.estimate_all(fit,q,g,k);after=a.estimate_all(fit2,q,g2,k);third=a.estimate_all(fd,q,gd,k)
  for lhs,rhs,last in zip(first,after,third):
   np.testing.assert_array_equal(np.array(lhs),np.array(rhs));np.testing.assert_array_equal(np.array(lhs),np.array(last))


def test_empty_mature_history_prior_and_no_same_day_learning():
 p=sample();panel=a.full_panel(p,U);fit=a.training(p,panel)
 q=pd.DataFrame({'ticker':['0'],'date':pd.to_datetime(['2020-01-10'])});g,date=a.groups(q,panel)
 conditional,unconditional=a.estimate_all(fit,q,g,22)
 np.testing.assert_array_equal(np.array(conditional).ravel(),[1,0,0]);np.testing.assert_array_equal(np.array(unconditional).ravel(),[1,0,0])
 assert g[0]==8 and np.isnat(date[0])
 for n in (432,433,434):
  x,B=a.log_channels(conditional,unconditional,n);assert not x.any() and not B.any()

def test_log_path_inactive_stages_telescoping_and_clip():
 conditional=[np.array([2.]),np.array([.2]),np.array([4.])];unconditional=[np.array([1.]),np.array([.1]),np.array([3.])]
 for n,total in [(432,2.3),(433,2.6),(434,2.8)]:
  x,B=a.log_channels(conditional,unconditional,n)
  np.testing.assert_allclose(x.sum(),np.log(total/1.3),rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(B,np.clip(np.log(total/1.3),-np.log(2),np.log(2)),rtol=1e-12,atol=1e-14)
  if n==432:np.testing.assert_array_equal(x[:,1:],0.)
  if n==433:np.testing.assert_array_equal(x[:,2],0.)
 conditional=[np.array([.5]),np.array([1.]),np.array([1.5])];unconditional=[np.ones(1)]*3
 x,B=a.log_channels(conditional,unconditional,434);assert x.sum()==0 and B[0]==0

def test_only_complete_seventeen_distinct_papers():
 p=sample();bad=p.loc[p.ticker.ne('16')];assert a.full_panel(bad,U).empty
 duplicate=pd.concat([p,p.iloc[:1]]);pd.testing.assert_frame_equal(a.full_panel(p,U),a.full_panel(duplicate,U),check_exact=True)
 conflict=p.iloc[:1].copy();conflict.rv=3
 with pytest.raises(AssertionError):a.full_panel(pd.concat([p,conflict]),U)

def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Wait for individual REZ'):a.forecasts('full',1,432)
