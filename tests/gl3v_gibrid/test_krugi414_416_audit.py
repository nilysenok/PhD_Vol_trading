"""Independent past-only compensation, simultaneous maturity and missing history."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit414',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi414_416.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
U=('A','B','C')
def stream():return pd.DataFrame({'ticker':['A','B','A','B','B'],'tp':pd.to_datetime(['2020-01-01','2020-01-01','2020-01-02','2020-01-02','2020-01-03']),'rv':[3.,7.,2.,1.,.5],a.BASE:1.})

def test_identity_including_small_and_large_ratios():
 z=np.array([1e-8,.01,.1,1.,2.,100.,1e8]);s=(z-1)/(z+1);j=(z-1)**2/(2*(z+1))
 np.testing.assert_allclose(s+j,(z-1)/2,rtol=1e-12,atol=1e-14)

def test_global_prior_is_strictly_before_whole_maturity_day():
 p=stream();alpha=1/np.sqrt(2);L=a.level_matrix(p,1,414,U)
 np.testing.assert_allclose(L.iloc[0],[alpha*.5,alpha*.75,0],rtol=1e-12,atol=1e-14)
 correction=(.5+2.25)/19
 np.testing.assert_allclose(L.iloc[1],[alpha*.5*(1-alpha)+alpha*(1/3+correction),alpha*.75*(1-alpha)+alpha*correction,0],rtol=1e-12,atol=1e-14)
 reverse=p.iloc[::-1].copy();pd.testing.assert_frame_equal(L,a.level_matrix(reverse,1,414,U),check_exact=True)

def test_personal_asymmetry_and_global_shrink():
 p=stream();alpha=1/np.sqrt(6);L=a.level_matrix(p,5,415,U);global_c=2.75/19
 expectedA=(1-alpha)*alpha*.5+alpha*(1/3+(.5+17*global_c)/18)
 expectedB=(1-alpha)*alpha*.75+alpha*((2.25+17*global_c)/18)
 np.testing.assert_allclose(L.iloc[1],[expectedA,expectedB,0],rtol=1e-12,atol=1e-14)
 assert L.A.iloc[2]==L.A.iloc[1]  # No decay/update without A observation.

def test_rms_scale_uses_only_old_own_squares_and_no_current_clipping():
 p=stream();alpha=1/np.sqrt(2);L=a.level_matrix(p,1,416,U)
 np.testing.assert_allclose(L.iloc[0],[alpha,3*alpha,0],rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(L.A.iloc[1],(1-alpha)*alpha+alpha/(1+np.sqrt(26/18)),rtol=1e-12,atol=1e-14)
 huge=p.iloc[:1].copy();huge.rv=1000
 assert a.level_matrix(huge,1,416,U).A.iloc[0]>100
 two=pd.concat([huge,huge.assign(tp=pd.Timestamp('2020-01-02'),rv=1.)],ignore_index=True)
 assert a.level_matrix(two,1,414,U).A.iloc[1]>1

def test_duplicates_count_once_conflicts_fail():
 p=stream()
 for n in (414,415,416):pd.testing.assert_frame_equal(a.level_matrix(p,1,n,U),a.level_matrix(pd.concat([p,p.iloc[:1]]),1,n,U),check_exact=True)
 duplicate=p.iloc[:1].copy();duplicate.rv=5
 with pytest.raises(AssertionError):a.level_matrix(pd.concat([p,duplicate]),1,414,U)

def test_fixed_queries_future_mutation_and_history_removal():
 p=stream();q=pd.DataFrame({'ticker':['A','A','C'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-02'])})
 for n in (414,415,416):
  L=a.level_matrix(p,22,n,U);x,dates=a.query_features(q,L)
  changed=p.copy();changed.loc[changed.tp.ge('2020-01-02'),'rv']=1e10
  after,observed=a.query_features(q,a.level_matrix(changed,22,n,U));np.testing.assert_array_equal(x,after);np.testing.assert_array_equal(dates,observed)
  dropped,observed=a.query_features(q,a.level_matrix(p.loc[p.tp.lt('2020-01-02')],22,n,U));np.testing.assert_array_equal(x,dropped);np.testing.assert_array_equal(dates,observed)
  assert not x[0].any() and np.isnat(dates[0]);assert dates[1]==np.datetime64('2020-01-01')

def test_missing_panel_carry_and_leave_own_out_channels():
 p=stream();L=a.level_matrix(p,1,414,U);q=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2020-01-04'])})
 x,date=a.query_features(q,L);own=L.A.iloc[-1];common=(L.B.iloc[-1]+L.C.iloc[-1])/2
 np.testing.assert_allclose(x,[[common,own-common,common*(own-common)]],rtol=1e-12,atol=1e-14)
 assert date[0]==np.datetime64('2020-01-03')
 empty=a.level_matrix(p.iloc[:0],1,414,U);x,date=a.query_features(q,empty);assert not x.any() and np.isnat(date[0])

def test_result_gate_requires_admission():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Wait for individual REZ'):a.forecasts('full',1,414)
