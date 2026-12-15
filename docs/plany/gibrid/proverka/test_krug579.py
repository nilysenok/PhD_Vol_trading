"""Independent K582 synthetic suite, no real data IO."""
import unittest,itertools
from fractions import Fraction
import numpy as np
import pandas as pd
import krug579 as m
class Synthetic579(unittest.TestCase):
 def prices(self,rr):
  rr=np.asarray(rr,float);return np.exp(np.r_[np.zeros((1,17)),np.cumsum(rr,axis=0)])[None,:,:]
 def test_ranks_and_ties(self):
  q=np.repeat(np.array([0,2,2,3])[:,None],17,1);got=m.rank_amplitudes(q)
  np.testing.assert_array_equal(got[:,0],[0,5,5,8]);self.assertEqual(m.rank_amplitudes(np.zeros((2,17),int)).sum(),0)
 def test_half_and_permutation_mean(self):
  L=np.array([1,4,0,2,8]);M=np.array([3,5,2,0,1]);mask=[np.arange(5)<2,np.arange(5)>=2]
  obs=sum(sum(Fraction(int(a*b)) for a,b in zip(L[g],M[g]))-Fraction(sum(L[g])*sum(M[g]),sum(g)) for g in mask)
  self.assertEqual(m.cross_bit(L,M,mask),int(obs>0))
  for g in mask:
   allp=[sum(int(a*b) for a,b in zip(L[g],perm)) for perm in itertools.permutations(M[g])]
   self.assertEqual(Fraction(sum(allp),len(allp)),Fraction(sum(L[g])*sum(M[g]),int(sum(g))))
 def test_const_and_zero(self):
  p=np.ones((1,51,17));v=m.stock_features(p);np.testing.assert_array_equal(v[0,:,:6],0);np.testing.assert_array_equal(v[0,:,-2:],25)
  r=np.repeat((-np.linspace(.0001,.004,50))[:,None],17,1);v=m.stock_features(self.prices(r));self.assertTrue((v[0,:,0]==1).all());self.assertTrue((v[0,:,3]==1).all())
 def test_contrarian(self):
  r=np.repeat(np.linspace(.0001,.004,50)[:,None],17,1);r[:,0]*=-1;v=m.stock_features(self.prices(r));self.assertEqual(v[0,0,0],0);self.assertEqual(v[0,0,1],1);self.assertEqual(v[0,0,3],0)
 def test_scale_names(self):
  rng=np.random.default_rng(59);p=self.prices(rng.normal(0,.01,(50,17)));v=m.stock_features(p)
  np.testing.assert_array_equal(v,m.stock_features(p*128));order=rng.permutation(17);np.testing.assert_array_equal(v[:,order],m.stock_features(p[:,:,order]))
 def test_self_excluded(self):
  r=np.full((50,17),-.001);r[:,0]=-np.linspace(.0001,.004,50);v=m.stock_features(self.prices(r));np.testing.assert_array_equal(v[0,0,:6],0)
 def test_two_pairs_and_gaps(self):
  p=np.full((1,51,17),np.nan);p[:,[0,1,2,26,27,28],:]=1.;v=m.stock_features(p);np.testing.assert_array_equal(v[0,:,:6],0);np.testing.assert_array_equal(v[0,:,-2:],np.tile([2,2],(17,1)))
  p[:,28,:]=np.nan;v=m.stock_features(p);self.assertTrue(np.isnan(v[0,:,:6]).all());np.testing.assert_array_equal(v[0,:,-2:],np.tile([2,1],(17,1)))
 def test_invalid_prices(self):
  for bad in (0,-1,np.inf):
   p=np.ones((1,51,17));p[0,0,0]=bad
   with self.assertRaises(AssertionError):m.stock_features(p)
 def test_no_x_variation(self):
  r=np.arange(1,45,dtype=float);t=np.r_[np.zeros(22,int),np.ones(22,int)];x=t.copy();c=m.hierarchy(r,t,x)
  np.testing.assert_array_equal(c['P']['values'],c['T']['values']);self.assertEqual(c['P']['contrast'],0.)
 def test_hierarchy_and_empty(self):
  r=np.arange(1,45,dtype=float);t=np.r_[np.zeros(22,int),np.ones(22,int)];x=np.tile([0,1],22);c=m.hierarchy(r,t,x)
  for bit in (0,1):
   mask=t==bit;counts=np.bincount(x[mask],minlength=2);v=c['P']['values'][2*bit:2*bit+2];parent=c['T']['values'][2*bit]
   self.assertAlmostEqual(float(np.dot(counts,v)/sum(counts)),parent,places=13)
  for cc in c.values():self.assertTrue((cc['values']>0).all());self.assertEqual(len(cc['beta']),10)
  z=m.hierarchy(np.zeros(44),t,x)
  for cc in z.values():np.testing.assert_array_equal(cc['values'],1.)
  z=m.hierarchy(r,np.zeros(44,int),x);self.assertTrue((z['P']['values']>0).all())
 def test_strict_query_and_future(self):
  rng=np.random.default_rng(51);prices=np.concatenate([self.prices(rng.normal(0,.01,(50,17))) for _ in range(4)])
  v=m.stock_features(prices);dates=pd.date_range('2016-01-01',periods=4)
  state={t:pd.DataFrame(v[:,j],index=dates,columns=m.FIELDS) for j,t in enumerate(m.TICKERS)}
  q=pd.DataFrame(dict(ticker=[m.TICKERS[0]],date=[dates[2]]));a=m.append(state,q)
  short={t:b[b.index<dates[2]] for t,b in state.items()};b=m.append(short,q);pd.testing.assert_frame_equal(a,b)
  mutated=prices.copy();mutated[2:]=1.;w=m.stock_features(mutated);np.testing.assert_array_equal(v[:2],w[:2]);self.assertEqual(a.feature_source.iloc[0],dates[1])
  for p in (pd.DataFrame(dict(timestamp=[pd.Timestamp('2016-01-01 10:00')]*2,close=[1.,1.])),pd.DataFrame(dict(timestamp=pd.to_datetime(['2016-01-01 10:10','2016-01-01 10:00']),close=[1.,1.]))):
   with self.assertRaises(AssertionError):m.price_grid(p,dates)
 def test_maturity_and_zero(self):
  p=pd.DataFrame(dict(date=pd.to_datetime(['2015-10-01']*3),tp=pd.to_datetime(['2015-12-31','2016-01-01','2016-01-02']),B=[1.,1.,1.],rv=[0.,2.,3.],h=[22]*3,ticker=['AFLT']*3))
  a=m.previous.mature(p,pd.Timestamp('2016-01-01'));self.assertEqual(len(a),1);self.assertEqual(a.rv.iloc[0],0.)
if __name__=='__main__':unittest.main(verbosity=2)
