"""Frozen S eligibility, bounded contrasts and dividend-preserving correction."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit186',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi186_188.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_ordinary_robust_and_contrast_coordinate_order():
 S=np.exp(np.array([[.1,.2,.3,-.4,-.5,-.6]]));L=np.ones(1)
 np.testing.assert_allclose(a.transform(S,L,186),[[.1,.2,.3]],atol=1e-15)
 np.testing.assert_allclose(a.transform(S,L,187),[[-.4,-.5,-.6]],atol=1e-15)
 np.testing.assert_allclose(a.transform(S,L,188),[[.5,.7,.9]],atol=1e-15)


def test_missing_S_is_neutral_but_bad_S_aborts():
 S=np.full((1,6),2.);S[0,0]=np.nan
 np.testing.assert_array_equal(a.transform(S,[2.],186),np.zeros((1,3)))
 for value in (0.,-1.,np.inf,-np.inf):
  changed=S.copy();changed[0,1]=value
  with pytest.raises(ValueError):a.transform(changed,[2.],186)


def test_each_signal_clipped_before_difference_without_second_clip():
 S=np.array([[np.exp(10),1.,1.,np.exp(-10),1.,1.]])
 np.testing.assert_array_equal(a.transform(S,[1.],188),[[4.,0.,0.]])


def test_only_nondividend_part_is_adjusted():
 p=pd.DataFrame({'M':[3.],'w':[.25],'f_harj':[2.],'L':[10.],'D':[5.],'C':[2.]})
 base=2*(3*8+5)
 np.testing.assert_allclose(a.forecast(p,[0.]),[base])
 np.testing.assert_allclose(a.forecast(p,[np.log(2)]),[106.])
 assert a.forecast(p,[np.log(2)]).iloc[0]!=base*2
 p.D=0.
 np.testing.assert_allclose(a.forecast(p,[np.log(2)]),a.forecast(p,[0.])*2)


def test_synthetic_future_training_does_not_change_queries_or_dividend():
 h=pd.DataFrame({'ticker':['A','A'],'tp':pd.to_datetime(['2020-01-02','2020-02-02']),'rv':[2.,8.],'H152_P22':[1.,1.]})
 X=np.array([[1.,1.,0.],[100.,100.,100.]])
 q=pd.DataFrame({'ticker':['A'],'date':[pd.Timestamp('2020-01-03')]});Q=np.array([[1.,1.,0.]])
 B,b=a.core.regression(h,X,q,Q,5);other,coef=a.core.regression(h.iloc[:1],X[:1],q,Q,5)
 np.testing.assert_array_equal(B,other);np.testing.assert_array_equal(b,coef)
