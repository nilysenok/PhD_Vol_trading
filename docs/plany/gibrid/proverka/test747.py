import unittest
from core747 import *
class T(unittest.TestCase):
 def test_graph(self):
  np.testing.assert_allclose(gram(Q),np.eye(16),atol=1.e-14)
  r,k,p=project(np.ones(136))
  np.testing.assert_allclose(k,Q,atol=1.e-15)
  np.testing.assert_allclose(r,p,atol=1.e-15)
  r,k,p=project(np.arange(136)*.01)
  np.testing.assert_allclose(k.sum(0),0.,atol=1.e-14)
  np.testing.assert_allclose(np.einsum('ij,ik->jk',A,r-p),0.,atol=1.e-13)
  self.assertGreater(abs(r-p).max(),.01)
  self.assertTrue(0<extremes(gram(r),gram(p))[0]<1)
 def test_own(self):
  x=np.linspace(-.9,.8,17);_,z,n=exclusion(x)
  np.testing.assert_allclose(signals(x[rest[:,::-1]]),z,atol=1.e-15)
  for i in names:
   y=x.copy();y[i]=.7
   _,s,_=exclusion(y)
   np.testing.assert_equal(s[(I==i)|(J==i)],z[(I==i)|(J==i)])
   for a,b in zip(z.T,s.T):np.testing.assert_equal(project(a)[1][i],project(b)[1][i])
 def test_empty(self):
  b=Bank();self.assertEqual(sum(ranks(b.G[0]).values()),0)
  self.assertEqual(rank(np.diag([0,1e-10,1.001e-10,1.])),2)
  for row in current(np.zeros((3,17))):self.assertEqual(row['zero'],408);self.assertEqual(row['upper'],0)
 def test_masks(self):
  b=Bank();v=np.arange(17)%2
  q=b.sync(np.ones(17,bool),v)
  self.assertEqual(q.sum(),64);self.assertEqual(b.both.sum(),136)
  s=np.arange('2015-01-01','2015-04-01',dtype='datetime64[D]')
  raw=pd.concat([pd.DataFrame(dict(ticker=t,date=s,rv=1.)) for t in NAMES])
  for h in H:
   _,v,m=label(raw,s[:45],h)
   self.assertEqual(m.sum(),(45-h)*17-int(h<20))
   alt=raw.copy();alt.loc[alt.date>=pd.Timestamp(s[45]),'rv']=0
   for sub in [alt,raw[raw.date<pd.Timestamp(s[45])]]:
    _,vv,mm=label(sub,s[:45],h)
    np.testing.assert_equal(v,vv);np.testing.assert_equal(m,mm)
if __name__=='__main__':unittest.main()
