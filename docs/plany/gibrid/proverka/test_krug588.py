"""Synthetic K591 gate; independent algebra, dates and integer arithmetic."""
import unittest
import numpy as np,pandas as pd
import krug588 as a

class Cases(unittest.TestCase):
 def test_integer_reversal(self):
  r=[1,3,2,7,3,8,2,9,2,10,3,11,3,12,4,13,4,14,5,15,6,25]
  def energy(x):return sum((int(y)-int(z))*abs(int(y)-int(z)) for z,y in zip(x,x[1:]))
  self.assertEqual(energy(r[::-1]),-energy(r));self.assertEqual(a.window_bits(r,[0]*22)[1],int(energy(r)>0))
 def test_python_precision(self):
  r=[10**30]*21+[10**31];self.assertEqual(a.window_bits(r,r),(1,1,0))
 def test_equal_windows_shape(self):
  r=[10]*17+[1,1,1,1,46];self.assertEqual(a.window_bits(r,[0]*22)[:2],(0,1))
 def test_empty_section(self):self.assertIsNone(a.window_bits([0]*17+[1]*5,[0]*22))
 def test_constant(self):self.assertEqual(a.window_bits([1]*22,[1]*22),(0,0,0))
 def test_composition(self):
  r=[2]*22;q=[1]*17+[2]*5;self.assertEqual(a.window_bits(r,q),(0,0,1))
 def test_composition_scale(self):
  r=list(range(1,23));q=[v//2 for v in r];self.assertEqual(a.window_bits(r,q),a.window_bits([v*10 for v in r],[v*10 for v in q]))
 def test_hierarchy_constant_x(self):
  h=a.hierarchy(np.arange(1,31.),np.arange(30)%2,np.zeros(30,int));np.testing.assert_array_equal(h['P']['values'],h['T']['values'])
 def test_hierarchy_zero(self):np.testing.assert_array_equal(a.hierarchy(np.zeros(30),np.arange(30)%2,np.arange(30)%2)['P']['values'],1)
 def test_parent_mass(self):
  r=np.arange(1,45.);t=np.arange(44)%2;x=np.arange(44)//2%2;h=a.hierarchy(r,t,x)
  for bit in (0,1):
   sel=t==bit;np.testing.assert_allclose(np.mean(h['P']['values'][2*t[sel]+x[sel]]),h['T']['values'][2*bit],rtol=1e-14)
 def test_delta(self):
  rng=np.random.default_rng(814)
  for _ in range(100):
   y,A,r=np.exp(rng.normal(size=3));d=a.loss(np.array([y]),np.array([A*r]))[0]-a.loss(np.array([y]),np.array([A]))[0]
   self.assertAlmostEqual(d,y/A*(1/r-1)+np.log(r),places=11)
 def test_envelope(self):
  for r in (.1,.8,1,1.3,4):
   y=2.;low=.1;high=5.;chosen=high if r>1 else low
   worst=y/chosen*(1/r-1)+np.log(r)
   for A in np.linspace(low,high,50):self.assertLessEqual(y/A*(1/r-1)+np.log(r),worst+1e-14)
 def test_direction(self):
  y,A,r=2.,1.,1.4;eps=1e-5;f=lambda x:y/(A*r**x)-np.log(y/(A*r**x))-1
  self.assertAlmostEqual((f(eps)-f(-eps))/(2*eps),-(y/A-1)*np.log(r),places=9)
 def test_scale_identity(self):
  y,A,r=2.,.7,1.5;K=y/A*(1/r-1);H=np.log(r)
  for scale in (.01,1.,100.):self.assertAlmostEqual((y/(scale*A)*(1/r-1)+H)*scale,K+scale*H,places=12)
 def test_support_per_k(self):
  q=pd.DataFrame(dict(t5=[1],t22=[1],t63=[1],x5=[1],x22=[1],x63=[np.nan],N1=[22],N2=[22]));self.assertTrue(a.ready(q,5)[0]);self.assertFalse(a.ready(q,63)[0])
 def states(self):
  states={}
  for t in a.TICKERS:
   data=np.array([[1,0,np.nan,1,1,1,22,22,1.,1.],[0,1,np.nan,0,0,0,22,22,2.,2.]])
   states[t]=pd.DataFrame(data,index=pd.to_datetime(['2016-01-01','2016-01-04']),columns=a.FIELDS)
  return states
 def test_no_current_day_required(self):
  states=self.states();ticker=a.TICKERS[0];q=pd.DataFrame(dict(ticker=[ticker],date=pd.to_datetime(['2016-01-03'])))
  out=a.append(states,q);self.assertEqual(out.x63.iloc[0],1);self.assertEqual(out.feature_source.iloc[0],pd.Timestamp('2016-01-01'))
 def test_asynchronous_donor(self):
  states=self.states();states[a.TICKERS[1]].index=pd.to_datetime(['2015-12-31','2016-01-02']);q=pd.DataFrame(dict(ticker=[a.TICKERS[0]],date=pd.to_datetime(['2016-01-03'])))
  self.assertEqual(a.append(states,q).x63.iloc[0],1)
 def test_missing_one_donor(self):
  states=self.states();states[a.TICKERS[1]].iloc[0,0]=np.nan;q=pd.DataFrame(dict(ticker=[a.TICKERS[0]],date=pd.to_datetime(['2016-01-03'])))
  out=a.append(states,q);self.assertTrue(np.isnan(out.x63.iloc[0]));self.assertEqual(out.x5.iloc[0],1)
 def test_tie_eight(self):
  states=self.states();t=a.TICKERS[0]
  for name in [n for n in a.TICKERS if n!=t][8:]:states[name].iloc[0,0]=0
  q=pd.DataFrame(dict(ticker=[t],date=pd.to_datetime(['2016-01-03'])));self.assertEqual(a.append(states,q).x63.iloc[0],0)
 def test_future_replacement(self):
  states=self.states();q=pd.DataFrame(dict(ticker=[a.TICKERS[0]],date=pd.to_datetime(['2016-01-03'])))
  before=a.append(states,q)
  for tab in states.values():tab.iloc[1,:]=1e20
  pd.testing.assert_frame_equal(before,a.append(states,q))
 def test_physical_cut(self):
  states=self.states();q=pd.DataFrame(dict(ticker=[a.TICKERS[0]],date=pd.to_datetime(['2016-01-03'])))
  pd.testing.assert_frame_equal(a.append(states,q),a.append({t:tab.loc[tab.index<q.date.iloc[0]] for t,tab in states.items()},q))
 def test_current_excluded(self):
  states=self.states();q=pd.DataFrame(dict(ticker=[a.TICKERS[0]],date=pd.to_datetime(['2016-01-04'])))
  self.assertEqual(a.append(states,q).x5.iloc[0],1)

if __name__=='__main__':unittest.main()

def test_relative_identity_and_single_dividend():
 base=pd.DataFrame(dict(w=[.25,.25],f_harj=[2.,2.],L=[4.,4.],M=[3.,3.],C=[2.,2.],D=[5.,5.],H152_P22=[31.,31.]))
 P=np.array([[2.,2.,2.],[4.,4.,4.]]);T=np.ones_like(P)*2
 F,B,b,r=a.relative_outer(base,P,T,1)
 assert F[0]==31.
 assert F[1]==2*(3*3.5*2+5)
 np.testing.assert_array_equal(b[:,0],0);np.testing.assert_array_equal(b[:,2],0);np.testing.assert_array_equal(b[:,1],21.)
 assert B[0]==0

def test_relative_joint_rescaling():
 base=pd.DataFrame(dict(w=[.5],f_harj=[2.],L=[3.],M=[1.],C=[1.],D=[.1],H152_P22=[2.6]))
 P=np.ones((1,3))*4;T=np.ones((1,3))*3
 np.testing.assert_array_equal(a.relative_outer(base,P,T,0)[0],a.relative_outer(base,P*8,T*8,0)[0])

def test_zero_rv_donor_is_not_eligible_even_positive_sections():
 dates=pd.date_range('2016-01-01',periods=22);rv=np.ones(22)*.01;rv[0]=0.
 source=pd.DataFrame(dict(ticker=a.TICKERS[0],date=dates,rv=rv))
 stamp=[d+pd.Timedelta(hours=h) for d in dates for h in (10,11)]
 bars=pd.DataFrame(dict(timestamp=stamp,open=1.,close=np.exp(np.arange(44)*.001)))
 tab=a.personal_features(source,bars)
 assert tab.iloc[-1].isna().all(), 'B unavailable when any of22 donor RV is zero'
