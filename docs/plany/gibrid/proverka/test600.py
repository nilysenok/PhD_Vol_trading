"""Independent K603 synthetic gate before any S01 read."""
import unittest
import numpy as np,pandas as pd
import profile600 as a
class Cases(unittest.TestCase):
 def data(self,n=50):
  rng=np.random.default_rng(600);dates=pd.date_range('2014-10-01',periods=n);rv=np.exp(rng.normal(size=(n,17)));jump=rv*rng.uniform(0,.3,(n,17));return dates,rv,jump
 def test_21_and22_pairs(self):
  d,r,j=self.data(23);p=a.describe(d,r,j);self.assertEqual(len(p['obs']['P'][0]),22);self.assertTrue(a.statistic(p['obs']['P'],'P')['valid']);self.assertFalse(a.statistic(a.describe(d[:-1],r[:-1],j[:-1])['obs']['P'],'P')['valid'])
 def test_no_bridge(self):
  d,r,j=self.data(30);r[10,0]=0;p=a.describe(d,r,j);self.assertEqual(len(p['obs']['P'][0]),27)
 def test_missing_name(self):
  d,r,j=self.data();r[:,2]=np.nan;p=a.describe(d,r,j);self.assertEqual(len(p['common']),0)
 def test_constant(self):
  x=np.ones((40,17))*.1;y=x.copy();self.assertIsNone(a.correlation(x,y)[0])
 def test_jump_ratio_sums(self):
  d,r,j=self.data();p=a.describe(d,r,j);s=a.statistic(p['obs']['J'],'J');np.testing.assert_allclose(s['raw'],j.sum(0)/r.sum(0),rtol=1e-14,atol=1e-14)
 def test_center_and_cycle_identities(self):
  rng=np.random.default_rng(1);c=a.centered(rng.normal(size=17));d=a.centered(rng.normal(size=17));p=dict(c=d,valid=True);q=dict(c=c,valid=True);e=a.evaluate(p,q)
  self.assertAlmostEqual(e['center'],np.mean(2*c*d-d*d),places=14);self.assertAlmostEqual(e['mse'][1:].mean(),np.mean(c*c+d*d),places=14)
  self.assertAlmostEqual(e['other'],(17*np.mean(c*c+d*d)-e['mse'][1])/16-e['mse'][1],places=14)
 def test_all_shifts_and_order(self):
  d=np.arange(17.);d=a.centered(d);v=a.actions(dict(valid=True,c=d));np.testing.assert_array_equal(v[1],d)
  for shift in range(17):np.testing.assert_array_equal(v[shift+1],d[(np.arange(17)+shift)%17]);self.assertEqual(set(v[shift+1]),set(d))
 def test_short_past_zero_all(self):np.testing.assert_array_equal(a.actions(dict(valid=False,c=np.ones(17))),0)
 def test_future_not_read_by_actions(self):
  d=np.arange(17.);past=dict(valid=True,c=d);expected=a.actions(past);future=np.ones(17)*1e10;np.testing.assert_array_equal(a.actions(past),expected)
 def test_physical_prefix(self):
  d,r,j=self.data(100);cut=d[50];old=d<cut;p=a.statistic(a.describe(d[old],r[old],j[old])['obs']['P'],'P');act=a.actions(p)
  r[~old]=10000;j[~old]=1e9;q=a.statistic(a.describe(d[old],r[old],j[old])['obs']['P'],'P');np.testing.assert_array_equal(act,a.actions(q))
 def test_delete_unchanged_union_and_two_pairs(self):
  d,r,j=self.data(40);p=a.describe(d,r,j);q=a.describe(d,r,j,delete=d[10]);self.assertEqual(q['union'],p['union']);self.assertEqual(len(q['obs']['P'][0]),len(p['obs']['P'][0])-2)
 def test_delete_isolated_common_date(self):
  d,r,j=self.data(40);r[9,0]=0;r[11,0]=0;p=a.describe(d,r,j);q=a.describe(d,r,j,delete=d[10]);self.assertIn(d[10],p['common']);self.assertEqual(len(q['obs']['P'][0]),len(p['obs']['P'][0]));self.assertEqual(len(q['common']),len(p['common'])-1)
 def test_no_pair_across_block_boundary(self):
  d,r,j=self.data(60);left=a.describe(d[:30],r[:30],j[:30]);right=a.describe(d[30:],r[30:],j[30:]);self.assertEqual(len(left['obs']['P'][0])+len(right['obs']['P'][0]),58)
 def test_joint_indices(self):
  x=np.arange(40.)[:,None]+np.arange(17.)[None,:];y=x*2;v,w=a.sample((x,y),np.array([35,3]));np.testing.assert_array_equal(v[:,1:]-v[:,:1],np.broadcast_to(np.arange(1,17),(40,16)));np.testing.assert_array_equal(w,2*v)
 def test_bootstrap_seed_and_quantile(self):
  d,r,j=self.data(50);old=a.describe(d,r,j)['obs']['J'];v,b,lo,hi=a.uncertainty(old,old,'J',2016);v2,b2,l2,h2=a.uncertainty(old,old,'J',2016);np.testing.assert_array_equal(v,v2);self.assertEqual(b,0);np.testing.assert_array_equal([lo,hi],np.quantile(v,[.025,.975],method='linear'))
 def test_invalid_bootstrap_has_no_interval(self):
  obs=(np.ones((30,17)),np.ones((30,17)));v,b,lo,hi=a.uncertainty(obs,obs,'P',2016);self.assertEqual(b,999);self.assertTrue(np.isnan(lo) and np.isnan(hi))
 def test_J_zero_defined(self):
  d,r,j=self.data();s=a.statistic((np.zeros_like(j),r),'J');self.assertTrue(s['valid']);np.testing.assert_array_equal(s['c'],0)
 def test_AR_common_factor_not_revenue_beta(self):
  t=np.arange(50.);L=np.column_stack([t*(1+j/20)+j for j in range(17)]);rv=np.exp(L/50);d=pd.date_range('2014-10-01',periods=50);p=a.describe(d,rv,np.zeros_like(rv));s=a.statistic(p['obs']['B'],'B');np.testing.assert_allclose(s['raw'],1,atol=1e-14)
if __name__=='__main__':unittest.main()

def test_optimized_delete_matches_full_rebuild():
 rng=np.random.default_rng(16);d=pd.date_range('2014-10-01',periods=50);r=np.exp(rng.normal(size=(50,17)));j=r*.1;r[10,0]=0;r[12,3]=0;base=a.describe(d,r,j)
 for date in (d[0],d[11],d[25],d[-1]):
  optimized=a.deleted(base,date);literal=a.describe(d,r,j,delete=date)
  for key in ('P','B','J'):
   for x,y in zip(optimized['obs'][key],literal['obs'][key]):np.testing.assert_array_equal(x,y)

def test_guard_before_source_access():
 import input600 as inp
 from unittest.mock import patch
 import pytest
 with patch.object(inp.ds,'dataset',side_effect=AssertionError('opened')):
  with pytest.raises(AssertionError):inp.read('2019-12-31')

def test_bad_IRAO_is_common_date_exclusion():
 d=pd.date_range('2015-01-01',periods=50);r=np.ones((50,17));j=r*.1;p=a.describe(d,r,j);assert pd.Timestamp('2015-01-20') not in p['common'];assert len(p['common'])==49;assert len(p['obs']['P'][0])==47
