"""Independent diagnostic hull tests; no real panes or scores opened."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('a501',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug501.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def primary():
 p=pd.DataFrame({'ticker':sorted(a.TICKERS),'date':pd.Timestamp('2019-01-01'),'tp':pd.Timestamp('2019-01-02'),'rv':1.});return a.primary(p)


def test_analytic_scenarios_and_infinite_upper_bound():
 rv=np.array([4.,.5]);F=np.ones(2);base=np.array([3-np.log(4),.5-np.log(.5)-1]);np.testing.assert_allclose(a.minimum_loss(rv,F,F),base,rtol=1e-12,atol=1e-13)
 np.testing.assert_allclose(a.minimum_loss(rv,F,np.inf),[0,base[1]],rtol=1e-12,atol=1e-13)
 np.testing.assert_allclose(a.minimum_loss(rv,.5*F,2*F),[1-np.log(2),0],rtol=1e-12,atol=1e-13)


def test_endpoint_projection_inside_zero_and_touching_boundaries():
 np.testing.assert_array_equal(a.minimum_loss([1.,2.,3.],[1.,1.,1.],[3.,3.,3.]),0.)
 expected=np.array([.5-np.log(.5)-1,2-np.log(2)-1]);np.testing.assert_allclose(a.minimum_loss([.5,4.],[1.,1.],[2.,2.]),expected,rtol=1e-12,atol=1e-13)
 for rv,lo,hi in (([0.],[1.],[2.]),([1.],[0.],[2.]),([1.],[2.],[1.]),([1.],[1.],[np.nan])):
  with pytest.raises(AssertionError):a.minimum_loss(rv,lo,hi)


def test_paper_weighting_is_mean17_not_panel_average():
 p=primary();extra=p.iloc[:1].copy();extra['date']+=pd.Timedelta(days=1);extra['tp']+=pd.Timedelta(days=1);p=pd.concat([p,extra],ignore_index=True);values=np.zeros(18);values[0]=2;values[-1]=4
 by,score=a.aggregate(p,values);assert score==3/17 and by.iloc[0]==3 and score!=values.mean()


def test_all_primary_keys_exact_and_permutation_invariance():
 p=primary();f=p.copy();f['prediction']=2.;reference=a.primary(p);order=np.random.default_rng(42).permutation(len(p));np.testing.assert_array_equal(a.aligned(reference,f.iloc[order],'prediction'),2.)
 for col,val in (('tp',pd.Timestamp('2019-01-03')),('rv',np.nextafter(1.,np.inf)),('date',pd.Timestamp('2019-01-03'))):
  bad=f.copy();bad.loc[0,col]=val
  with pytest.raises(AssertionError):a.aligned(reference,bad,'prediction')
 for bad in (f.iloc[:-1],pd.concat([f,f.iloc[:1]],ignore_index=True)):
  with pytest.raises(AssertionError):a.aligned(reference,bad,'prediction')


def test_invalid_forecast_or_missing_paper_rejected():
 p=primary();f=p.copy();f['prediction']=2.
 for value in (0.,-1.,np.nan,np.inf):
  bad=f.copy();bad.loc[0,'prediction']=value
  with pytest.raises(AssertionError):a.aligned(p,bad,'prediction')


def test_protected_cash_band_contains_baseline_and_caps_only_risk():
 p=pd.DataFrame({'w':[.25,.25],'f_harj':[2.,2.],'L':[2.,2.],'M':[1.,1.],'C':[3.,3.],'D':[0.,1.]});p[a.BASE]=p.C*(2+p.D);lo,hi=a.band(p)
 np.testing.assert_array_equal(lo,[3.,6.]);np.testing.assert_array_equal(hi,[12.,15.]);assert lo[1]>p[a.BASE].iloc[1]/2 and hi[1]<2*p[a.BASE].iloc[1]
 bad=p.copy();bad.loc[1,a.BASE]=100
 with pytest.raises(AssertionError,match='contain'):a.band(bad)


def test_expanding_hull_never_increases_minimum_loss_and_block_threshold():
 rv=np.array([.1,1.,2.,10.]);one=a.minimum_loss(rv,1.,1.);two=a.minimum_loss(rv,.5,2.);three=a.minimum_loss(rv,.1,np.inf);assert (three<=two).all() and (two<=one).all()
 assert not bool(1e-10>1e-10) and bool(np.nextafter(1e-10,np.inf)>1e-10)


def test_explicit_gate_blocks_all_real_reads_before_signal():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='explicit parent signal'):a.calculate()
