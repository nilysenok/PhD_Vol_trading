"""Independent K590 synthetic gate, no historical observations."""
import unittest,itertools,math
import numpy as np,pandas as pd
import krug587 as a

def literal(c,v):
 c=list(c);v=list(v)
 if not all(math.isfinite(x) and x>0 for x in c) or not all(math.isfinite(x) and x>=0 and x==int(x) for x in v) or not 0<sum(v)<2**50:return None,False,False,False
 def boundaries(v):
  out=[0];total=sum(v)
  for k in range(1,5):
   for j in range(1,46):
    if 5*sum(v[:j])>=k*total:out.append(j);break
  return out+[45]
 V,R=boundaries(v),boundaries(v[::-1]);dv=len(set(V))<6;dr=len(set(R))<6
 if dv or dr:return None,True,dv,dr
 def stats(p):
  z=[int(np.rint(1e8*np.log(c[j]/c[i]))) for i,j in zip(p,p[1:])];assert all(abs(x)<=300000000 for x in z)
  return sum(x*x for x in z),sum(x*abs(x) for x in z),sum(x*y for x,y in zip(z,z[1:]))
 E,D,A=stats([0,9,18,27,36,45]);EV,DV,AV=stats(V);ER,DR,AR=stats(R);EJ,_,_=stats(list(range(46)))
 return [EV>ER,DV<DR,AV>AR,E>EJ,D<0,A>0,45,45],True,False,False
class Cases(unittest.TestCase):
 def check(self,c,v):
  x=a.day_measure(c,v);y=literal(c,v);self.assertEqual(x[1:],y[1:])
  if y[0] is None:self.assertIsNone(x[0])
  else:np.testing.assert_array_equal(x[0],y[0])
  return x
 def test_uniform(self):
  c=np.exp(np.linspace(0,.1,46));x=self.check(c,np.ones(45))[0];np.testing.assert_array_equal(x[:3],0)
 def test_flat(self):np.testing.assert_array_equal(self.check(np.ones(46),np.arange(1,46))[0][:6],0)
 def test_brute(self):
  rng=np.random.default_rng(42)
  for _ in range(80):
   c=np.exp(rng.normal(0,.01,46));v=rng.integers(0,20,45);self.check(c,v)
 def test_reverse(self):
  c=np.exp(np.sin(np.arange(46))*.01);v=np.arange(1,46)
  x=self.check(c,v)[0];y=self.check(c,v[::-1])[0]
  self.assertEqual(y[0],int(not x[0]) if a.energy(np.rint(1e8*np.log(c[a.boundaries(v)[1:]]/c[a.boundaries(v)[:-1]])).astype(np.int64))[0]!=a.energy(np.rint(1e8*np.log(c[a.boundaries(v[::-1])[1:]]/c[a.boundaries(v[::-1])[:-1]])).astype(np.int64))[0] else 0)
  np.testing.assert_array_equal(a.boundaries(v),a.boundaries(v[::-1][::-1]))
 def test_duplicate_and_zero(self):
  c=np.ones(46)
  for p in (0,22,44):
   v=np.zeros(45);v[p]=100;x=self.check(c,v);self.assertTrue(x[1] and x[2] and x[3])
  self.assertEqual(self.check(c,np.zeros(45)),(None,False,False,False))
 def test_bad_mass(self):
  c=np.ones(46)
  for v in (np.ones(45)*.5,np.ones(45)*-1,np.ones(45)*float('inf'),np.ones(45)*2**49):self.assertIsNone(self.check(c,v)[0])
 def test_missing_and_bounds(self):
  c=np.ones(46);c[9]=np.nan;self.assertIsNone(self.check(c,np.ones(45))[0])
  d=np.full(45,300000000,np.int64);self.assertEqual(a.energy(d)[0],4050000000000000000)
  c=np.exp(np.arange(46)*4.)
  with self.assertRaises(AssertionError):a.day_measure(c,np.ones(45))
 def test_same_endpoints(self):
  c=np.ones(46);d=np.exp(.1*np.sin(np.arange(46)));d[-1]=d[0]
  self.assertFalse(np.array_equal(a.day_measure(c,np.arange(1,46))[0],a.day_measure(d,np.arange(1,46))[0]))
 def data(self):
  dates=pd.date_range('2014-06-09',periods=90);source=pd.DataFrame(dict(ticker='IRAO',date=dates,rv=.01))
  bars=pd.DataFrame(dict(timestamp=[d+pd.Timedelta(minutes=int(m)) for d in dates for m in a.AXIS],open=1.,high=2.,low=.5,close=np.tile(np.exp(.01*np.sin(np.arange(51))),90),volume=np.tile(np.arange(1,52),90)))
  return source,bars
 def test_future_and_prefix(self):
  source,bars=self.data();cut=source.date.iloc[65];own=a.personal_features(source,bars);short=a.personal_features(source[source.date<cut],bars[bars.timestamp<cut]);bars.loc[bars.timestamp>=cut,'volume']=0;source.loc[source.date>=cut,'rv']=0;changed=a.personal_features(source,bars)
  pd.testing.assert_frame_equal(short,own.loc[short.index]);pd.testing.assert_frame_equal(short,changed.loc[short.index]);q=pd.DataFrame(dict(ticker=['IRAO'],date=[cut]));pd.testing.assert_frame_equal(a.append({'IRAO':short},q),a.append({'IRAO':changed},q))
 def test_positions(self):
  source,bars=self.data();own=a.personal_features(source,bars);minute=bars.timestamp.dt.hour*60+bars.timestamp.dt.minute
  bars.loc[minute.isin([600,1070,1080,1090,1100]),['close','volume']]=np.nan;bars.loc[minute==610,'volume']=np.nan
  changed=a.personal_features(source,bars);pd.testing.assert_frame_equal(own,changed)
 def test_hierarchy(self):
  v=a.hierarchy([1.,2.,3.,4.],[0,0,1,1],[0,0,0,0]);np.testing.assert_array_equal(v['P']['values'],v['T']['values'])
if __name__=='__main__':unittest.main(verbosity=2)
