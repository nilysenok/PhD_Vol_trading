"""Known target dates only, calendar direction and same-origin shifts."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit267',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi267_269.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def history():return pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-06-05','2020-06-08','2020-06-09']),'tp':pd.to_datetime(['2020-06-06','2020-06-09','2020-06-11'])})

def test_actual_target_direction_and_weekend_origin_roll_backward():
 p=history();np.testing.assert_array_equal(a.calendar_errors(p,1),[-2,0,1])
 p=pd.DataFrame({'date':[pd.Timestamp('2020-06-06')],'tp':[pd.Timestamp('2020-06-09')]})
 np.testing.assert_array_equal(a.calendar_errors(p,1),[1.])

def test_middle_prior_and_strict_unknown_target_exclusion():
 p=history();q=pd.DataFrame({'ticker':['A','A','A'],'date':pd.to_datetime(['2020-06-06','2020-06-11','2020-06-12'])})
 l,r=a.weights(p,q,1,5);np.testing.assert_allclose(l,[0,1/7,1/8]);np.testing.assert_allclose(r,[0,0,1/8])
 before=q.iloc[:2]
 for x,y in zip(a.weights(p,before,1,5),a.weights(p.iloc[:2],before,1,5)):np.testing.assert_array_equal(x,y)

def test_same_origin_zero_shift_does_not_read_future_rows_or_price():
 rows=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-06-02')]})
 prices=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-06-01','2020-06-02']),'close':[100.,10000.]})
 events=pd.DataFrame({'ticker':['A'],'known':[pd.Timestamp('2020-06-01')],'stop':[pd.Timestamp('2020-06-05')],'record':[pd.Timestamp('2020-06-03')],'amount':[10.]})
 minus=a.old.bank(rows,0,events,prices);plus=a.old.bank(rows,2,events,prices)
 np.testing.assert_allclose(minus,np.full((1,4),.01));np.testing.assert_array_equal(plus,np.zeros((1,4)))

def test_three_directional_mixtures():
 D=np.array([1.]);l=np.array([.2]);r=np.array([.3])
 np.testing.assert_allclose(a.dividend(D,2.,4.,l,r,267),[1.2])
 np.testing.assert_allclose(a.dividend(D,2.,4.,l,r,268),[1.9])
 np.testing.assert_allclose(a.dividend(D,2.,4.,l,r,269),[2.1])

def test_unchanged_dividend_exactly_preserves_frozen_base():
 p=pd.DataFrame({a.BASE:[1.23456789012345],'D':[0.],'C':[1.],'M':[1.],'w':[.25],'f_harj':[1.],'L':[1.]})
 np.testing.assert_array_equal(a.apply(p,np.array([0.])),p[a.BASE])
