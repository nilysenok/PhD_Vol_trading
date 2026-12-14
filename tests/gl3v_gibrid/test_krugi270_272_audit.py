from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit270',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi270_272.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def test_projection_switch_is_origin_date_not_actual_target():
 origin=pd.Series(pd.to_datetime(['2025-02-28','2025-03-01']))
 fixed=np.array(['2025-03-03','2025-03-04'],dtype='datetime64[ns]');public=np.array(['2025-03-01','2025-03-02'],dtype='datetime64[ns]')
 np.testing.assert_array_equal(a.combine_dates(origin,fixed,public),[fixed[0],public[1]])

def test_price_strictly_prior_public_dates_and_expired_versions():
 rows=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-06-02','2020-06-03'])})
 pf=np.array(['2020-06-02','2020-06-02'],dtype='datetime64[ns]')
 prices=pd.DataFrame({'ticker':['A','A','A'],'date':pd.to_datetime(['2020-06-01','2020-06-02','2020-06-03']),'close':[100.,10000.,20000.]})
 events=pd.DataFrame({'ticker':['A'],'known':[pd.Timestamp('2020-06-01')],'stop':[pd.Timestamp('2020-06-03')],'record':[pd.Timestamp('2020-06-03')],'amount':[10.]})
 np.testing.assert_allclose(a.additions(rows,pf,events,prices),[[.0075,.0075],[0.,0.]])

def test_settlement_holiday_rules_differ_without_future_schedule():
 rows=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-04-29')]})
 prices=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-04-28')],'close':[100.]})
 events=pd.DataFrame({'ticker':['A'],'known':[pd.Timestamp('2020-04-01')],'stop':[pd.Timestamp('2020-05-10')],'record':[pd.Timestamp('2020-05-04')],'amount':[10.]})
 # Ordinary settlement gap May1; fixed-holiday settlement gap Apr30.
 np.testing.assert_allclose(a.additions(rows,np.array(['2020-05-01'],dtype='datetime64[ns]'),events,prices),[[.0075,0.]])

def test_shift_weight_maturity_cold_start_and_clip():
 p=pd.DataFrame({'ticker':['A','A'],'tp':pd.to_datetime(['2020-01-01','2020-01-03']),'rv':[8.,1.],a.BASE:[1.,1.],'C':[1.,1.],'D':[0.,0.]})
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-03')]});T=np.array([1.,100.])
 np.testing.assert_array_equal(a.shift_weight(p,T,q,5),a.shift_weight(p.iloc[:1],T[:1],q,5))
 q.date=pd.Timestamp('2019-12-31');np.testing.assert_array_equal(a.shift_weight(p,T,q,5),[0.])
