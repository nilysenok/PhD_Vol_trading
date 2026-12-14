"""Residual structure, prior centering and unclipped channel magnitudes."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit312',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi312_314.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=tuple(['A']+[f'B{i}' for i in range(12)])

def source(residual):
 times=pd.date_range('2020-01-01 10:00',periods=len(residual),freq='10min')
 return pd.DataFrame([dict(ticker=t,timestamp=stamp,r=float(residual[i]) if t=='A' else 0.) for t in U for i,stamp in enumerate(times)])

def test_direction_uses_abs_total_not_mean_sign():
 p=source(np.r_[np.full(12,2.),np.full(12,-1.)]);d=a.daily(p,312,U).set_index('ticker')
 np.testing.assert_allclose(d.loc['A','value'],1/3)
 p.r=-p.r;np.testing.assert_allclose(a.daily(p,312,U).set_index('ticker').loc['A','value'],1/3)

def test_single_residual_candle_concentration_and_clock():
 residual=np.zeros(24);residual[12]=2.;p=source(residual)
 np.testing.assert_allclose(a.daily(p,313,U).set_index('ticker').loc['A','value'],1.)
 np.testing.assert_allclose(a.daily(p,314,U).set_index('ticker').loc['A','value'],120/500)

def test_zero_residual_and_short_day_invalid_but_zero_market_valid():
 assert a.daily(source(np.zeros(24)),312,U).empty
 assert a.daily(source(np.ones(23)),312,U).empty
 # m==0 does not invalidate residual structure as long as e has positive norm.
 np.testing.assert_allclose(a.daily(source(np.ones(24)),312,U).set_index('ticker').loc['A','value'],1.)

def test_center_uses_twenty_two_previous_valid_observations():
 p=pd.DataFrame({'ticker':['A']*24,'date':pd.date_range('2020-01-01',periods=24,freq='7D'),'value':np.arange(24.)})
 c=a.centered(p);assert len(c)==2 and c.date.min()==p.date.iloc[22]
 np.testing.assert_allclose(c.value,[11.5,11.5])
 changed=p.copy();changed.loc[23,'value']=1000.
 np.testing.assert_array_equal(a.centered(changed).iloc[:1].value,c.iloc[:1].value)

def test_features_strictly_previous_centered_sessions_and_full_windows():
 p=pd.DataFrame({'ticker':['A']*6,'date':pd.date_range('2020-01-01',periods=6,freq='7D'),'value':np.arange(1.,7.)})
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-02-05')]})
 np.testing.assert_array_equal(a.old.features(p,q),[[5,3,0]])
 np.testing.assert_array_equal(a.old.features(p,q),a.old.features(p.iloc[:5],q))

def test_channels_absolute_per_row_before_clipping_not_abs_mean():
 p=pd.DataFrame({'x1':[1.,-1.],'x2':[1.,-1.],'x3':[1.,1.],'b1':[2.,2.],'b2':[-2.,-2.],'b3':[0.,0.]})
 np.testing.assert_array_equal(a.mean_abs_channels(p),[2.,2.,0.])
