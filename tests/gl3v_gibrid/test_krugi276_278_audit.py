"""Synthetic only: source gate, current-version ages and DVCA stage."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit276',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi276_278.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def plans():
 return pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2020-06-05']*2),'plan':pd.to_datetime(['2020-06-06','2020-06-07']),'known':pd.to_datetime(['2020-06-04','2020-06-05'])})

def query():return pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-06-05')]})

def test_real_source_gate_blocks_before_pass():
 assert not a.APPROVED
 with pytest.raises(AssertionError):a.active()
 with pytest.raises(AssertionError,match='Real audit must wait'):a.forecasts('full',1,276)
 with pytest.raises(AssertionError):a.require_pass(dict(status='BUILT_AWAIT_AUTHOR'))

def test_freshness_maximum_of_current_versions_not_sum():
 p=plans();PF=np.array(['2020-06-08'],dtype='datetime64[ns]')
 np.testing.assert_array_equal(a.features(query(),PF,p,None,276),[[0,1,0]])
 np.testing.assert_allclose(a.features(query(),PF,p.iloc[:1],None,276),[[0,2**(-1/7),0]])

def test_waiting_length_and_weekend_center_neighbors():
 p=plans();PF=np.array(['2020-06-08'],dtype='datetime64[ns]')
 np.testing.assert_allclose(a.features(query(),PF,p,None,277),[[0,2/30,0]])
 for day,expected in [('2020-06-05',[1,0,0]),('2020-06-09',[0,0,1])]:
  np.testing.assert_array_equal(a.features(query(),np.array([day],dtype='datetime64[ns]'),p,None,276),[expected])
 p.known=pd.Timestamp('2020-01-01')
 np.testing.assert_array_equal(a.features(query(),PF,p,None,277),[[0,1,0]])

def test_dvca_known_positive_stage_and_inclusive_thirty_one_days():
 p=plans().iloc[:1];PF=np.array(['2020-06-08'],dtype='datetime64[ns]')
 events=pd.DataFrame({'ticker':['A'],'known':[pd.Timestamp('2020-06-04')],'stop':[pd.Timestamp('2020-06-06')],'record':[pd.Timestamp('2020-07-07')]})
 np.testing.assert_array_equal(a.features(query(),PF,p,events,278),[[0,1,0]])
 for field,value in [('record',pd.Timestamp('2020-07-08')),('known',pd.Timestamp('2020-06-06')),('stop',pd.Timestamp('2020-06-05'))]:
  changed=events.copy();changed[field]=value
  np.testing.assert_array_equal(a.features(query(),PF,p,changed,278),np.zeros((1,3)))

def test_nonmatching_and_future_daily_rows_cannot_supply_signal():
 p=plans();p.date=pd.Timestamp('2020-06-06')
 np.testing.assert_array_equal(a.features(query(),np.array(['2020-06-08'],dtype='datetime64[ns]'),p,None,276),np.zeros((1,3)))
 np.testing.assert_array_equal(a.features(query(),np.array(['2020-06-11'],dtype='datetime64[ns]'),plans(),None,276),np.zeros((1,3)))
