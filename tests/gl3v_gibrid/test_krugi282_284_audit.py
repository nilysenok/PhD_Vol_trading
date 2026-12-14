"""Inclusive waiting windows, stage boundaries and OR over active plans."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit282',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi282_284.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def query(n=1):return pd.DataFrame({'ticker':['A']*n,'date':[pd.Timestamp('2020-06-01')]*n})
def plan(dates,known='2020-06-01'):
 return pd.DataFrame({'ticker':['A']*len(dates),'date':[pd.Timestamp('2020-06-01')]*len(dates),'plan':pd.to_datetime(dates),'known':[pd.Timestamp(known)]*len(dates)})

def test_positive_window_edges_and_outside():
 for d,expected in [(0,[0,0,0]),(1,[1,0,0]),(3,[1,0,0]),(4,[0,1,0]),(10,[0,1,0]),(11,[0,0,1]),(21,[0,0,1]),(22,[0,0,0])]:
  p=plan([pd.Timestamp('2020-06-01')+pd.Timedelta(days=d)])
  np.testing.assert_array_equal(a.features(query(),np.array(['2020-06-01'],dtype='datetime64[ns]'),p,282),[expected])

def test_negative_windows_use_calendar_day_direction():
 p=plan(['2020-06-01'])
 for d,expected in [(1,[1,0,0]),(4,[0,1,0]),(11,[0,0,1]),(21,[0,0,1]),(22,[0,0,0])]:
  PF=np.array([np.datetime64('2020-06-01')+np.timedelta64(d,'D')],dtype='datetime64[ns]')
  np.testing.assert_array_equal(a.features(query(),PF,p,283),[expected])

def test_stage_exact_boundaries_and_zero_length():
 p=plan(['2020-06-04'])
 for day,expected in [('2020-05-31',[0,0,0]),('2020-06-01',[1,0,0]),('2020-06-02',[0,1,0]),('2020-06-03',[0,0,1]),('2020-06-04',[0,0,1]),('2020-06-05',[0,0,0])]:
  np.testing.assert_array_equal(a.features(query(),np.array([day],dtype='datetime64[ns]'),p,284),[expected])
 np.testing.assert_array_equal(a.features(query(),np.array(['2020-06-01'],dtype='datetime64[ns]'),plan(['2020-06-01']),284),[[0,0,1]])

def test_or_not_counts_and_no_other_daily_source():
 p=plan(['2020-06-02','2020-06-03','2020-06-05','2020-06-12'])
 PF=np.array(['2020-06-01'],dtype='datetime64[ns]')
 np.testing.assert_array_equal(a.features(query(),PF,p,282),[[1,1,1]])
 future=p.copy();future.date+=pd.Timedelta(days=1)
 np.testing.assert_array_equal(a.features(query(),PF,future,282),np.zeros((1,3)))

def test_source_gate_precedes_real_forecast_reads():
 assert not a.old.APPROVED
 import pytest
 with pytest.raises(AssertionError,match='Real audit must wait'):a.forecasts('full',1,282)
