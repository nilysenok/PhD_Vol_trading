from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked450',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi450_452.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=['A','B']+[f'T{i}' for i in range(15)]

def sample():return {(0,'A',2015):a.phase('2015-01-12'),(0,'A',2016):a.phase('2016-01-10'),(0,'A',2017):a.phase('2017-01-01'),(0,'B',2015):a.phase('2015-01-13'),(0,'B',2017):a.phase('2017-01-07'),(0,'B',2018):a.phase('2018-02-01')}

def test_manual_risk_sets_include_absent_years():
 annual=sample();t='2019-01-10';PF='2019-01-12'
 np.testing.assert_allclose(a.seasonal(annual,t,PF,450,U)[:2,0],[13/462]*2,rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.seasonal(annual,t,PF,451,U)[:2,0],[1/3,3/14],rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.seasonal(annual,t,PF,452,U)[0,0],227/672,rtol=1e-12,atol=1e-14)
 #DVCA begins2017, with2018 absent explicitly contributing risk.
 annual[(2,'A',2017)]=a.phase('2017-01-12')
 np.testing.assert_allclose(a.seasonal(annual,t,PF,450,U)[0,2],1/35,rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.seasonal(annual,t,PF,451,U)[0,2],1/3,rtol=1e-12,atol=1e-14)


def test_first_known_year_first_day_and_zero_history():
 events=pd.DataFrame(dict(ticker=['A','A','A'],kind=[0,0,0],known=pd.to_datetime(['2019-01-10','2019-01-01','2018-12-31']),publication_year=[2019,2018,2018]))
 first=a.first_in_year(events);assert first[(0,'A',2019)]==a.phase('2019-01-01') and first[(0,'A',2018)]==a.phase('2018-12-31')
 for n in (450,451,452):
  np.testing.assert_array_equal(a.seasonal({(0,'A',2014):3},'2015-01-01','2015-01-03',n,U),0.)
  #First message on the current first day is already known, independently of publication year.
  np.testing.assert_array_equal(a.seasonal(first,'2019-01-01','2019-01-02',n,U)[0,0],0.)


def test_current_known_first_suppresses_own_channel_only():
 annual=sample();annual[(1,'A',2018)]=a.phase('2018-01-12');annual[(0,'A',2019)]=a.phase('2019-01-10')
 for n in (450,451,452):
  out=a.seasonal(annual,'2019-01-10','2019-01-12',n,U);assert out[0,0]==0. and out[1,0]>0 and out[0,1]>0


def test_year_change_no_january_wrap_leap_and2026_off():
 annual=sample()
 for n in (450,451,452):
  np.testing.assert_array_equal(a.seasonal(annual,'2019-12-31','2020-01-01',n,U),0.)
  np.testing.assert_array_equal(a.seasonal({(0,'A',2025):2},'2026-01-01','2026-01-02',n,U),0.)
  np.testing.assert_array_equal(a.seasonal({(0,'A',2018):a.phase('2018-12-31')},'2019-01-01','2019-01-02',n,U),0.)
 assert [a.phase(d) for d in ('2000-02-28','2000-02-29','2000-03-01')]==[59,60,61]
 np.testing.assert_allclose(a.seasonal({(0,'A',2023):61},'2024-02-28','2024-02-29',451,U)[0,0],3/35,rtol=1e-12,atol=1e-14)


def test_zero_own_risk_history_can_borrow_other_issuers():
 annual={(0,'A',y):1 for y in range(2015,2019)};annual[(0,'B',2018)]=12
 assert a.seasonal(annual,'2019-01-10','2019-01-12',451,U)[0,0]==0.
 assert a.seasonal(annual,'2019-01-10','2019-01-12',452,U)[0,0]>0


def test_future_messages_do_not_change_any_query():
 events=pd.DataFrame([dict(ticker=k[1],kind=k[0],known=pd.Timestamp(year=k[2],month=1,day=12)) for k in sample()])
 #Create actual calendar dates in all previous years, then append unavailable current/future years.
 prior=a.first_in_year(events);later=pd.concat([events,pd.DataFrame(dict(ticker=['A','B'],kind=[0,2],known=pd.to_datetime(['2019-12-31','2025-01-12'])))],ignore_index=True);changed=a.first_in_year(later)
 for n in (450,451,452):np.testing.assert_array_equal(a.seasonal(prior,'2019-01-10','2019-01-12',n,U),a.seasonal(changed,'2019-01-10','2019-01-12',n,U))


def test_slopes_strict_maturity():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);other=p.copy();cut=pd.Timestamp('2000-01-05');other.loc[other.tp.ge(cut),'rv']=1e10
 for k in (5,22,63):
  for x,y in zip(a.slopes.regression(p,X,k),a.slopes.regression(other,X,k)):np.testing.assert_array_equal(x[p.date.le(cut)],y[p.date.le(cut)])
