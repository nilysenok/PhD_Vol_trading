from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('checked366',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi366_368_early.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def sample():return pd.DataFrame(dict(ticker=['A','A','B'],g=[0,-1,0],y=[1.,10.,20.],B=[1.,1.,1.]))


def test_Z_R_I_common_tail_and_minus1_group_exclusion():
 p=sample();m=a.train(p,366)
 np.testing.assert_allclose(m['prior'],[17/3,31/3,2/3]);assert m['L']==7. and m['exceedances']==2
 np.testing.assert_allclose(m['groups']['0'],(np.array([9.,21.,1.])+17*np.array(m['prior']))/19)
 z=a.lookup(p,m);q=z[p.g.eq(-1)]
 np.testing.assert_array_equal(q[['Z0','R0','I0']],q[['Z1','R1','I1']])
 #All N count toward I's denominator; no positive-only denominator here.
 np.testing.assert_allclose(q.I0,(1+22*2/3)/24)


def test_three_rules_and_channels_are_fixed_direction_not_trust():
 p=sample();m=a.train(p,366);z=a.lookup(p,m)
 expected={'P5':(z.Z0,z.Z1),'P22':(z.R0,z.R1),'P63':(z.Z0+z.I0*7,z.Z1+z.I1*7)}
 for rule,(v0,v1) in expected.items():
  T0,T1,Z0,Z1=a.totals(p,m,rule);np.testing.assert_array_equal(T0,v0);np.testing.assert_array_equal(T1,v1)
  x=a.signal(p,m,rule,True);np.testing.assert_allclose(x.sum(axis=1),np.log(T1/T0),atol=2e-16)
  np.testing.assert_array_equal(x[p.g.eq(-1)].sum(axis=1),0.)
  np.testing.assert_array_equal(x[p.g.eq(-1),0],0.)
  np.testing.assert_array_equal(a.signal(p,m,rule,False),0.)


def test_no_tail_means_L0_and_all_three_predictions_equal():
 p=sample();p.y=[1.,8.,2.];m=a.train(p,366);assert m['exceedances']==0 and m['L']==0.
 ref=a.totals(p,m,'P5')
 for rule in a.RULES:
  got=a.totals(p,m,rule)
  for x,y in zip(ref,got):np.testing.assert_array_equal(x,y)


def test_exclude_exactly_one_IRAO_target_only_from_training():
 p=pd.DataFrame(dict(ticker=['IRAO','A','IRAO'],date=pd.to_datetime(['2015-01-19','2015-01-19','2016-01-19']),tp=pd.to_datetime(['2015-01-20','2015-01-20','2016-01-20'])))
 tr,va=a.training_split(p,2016);assert tr.index.tolist()==[1] and va.index.tolist()==[2]
 with pytest.raises(AssertionError):a.training_split(p.iloc[1:],2016)
 with pytest.raises(AssertionError):a.training_split(pd.concat([p,p.iloc[:1]]),2016)


def test_T1_T0_exact_boundary_sums_to_exact_zero():
 p=pd.DataFrame(dict(ticker=['A'],g=[0]))
 m={'table':[dict(ticker='A',g=0,Z0=1.,R0=2.,I0=.1,Z1=1.5,R1=2.,I1=.05)],'L':10.}
 for rule in ('P22','P63'):
  x=a.signal(p,m,rule,True);np.testing.assert_array_equal(x.sum(axis=1),0.)
  assert (x!=0).any()


def test_disabling_each_rule_does_not_change_other_rule_signal():
 p=sample();m=a.train(p,366)
 on={rule:a.signal(p,m,rule,True) for rule in a.RULES}
 for off in a.RULES:
  actual={rule:a.signal(p,m,rule,rule!=off) for rule in a.RULES}
  for rule in a.RULES:
   if rule!=off:np.testing.assert_array_equal(actual[rule],on[rule])
