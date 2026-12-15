from core673 import *
from test671 import panel
import unittest
class Checks(unittest.TestCase):
 def test_shape(self):
  p=.5;m=np.array([.5,1.5])
  X=contribution(p,m,1.,np.array([.7,.5,.7]),np.array([[.5,1.5],[.6,1.6],[.6,1.4]]))
  np.testing.assert_allclose(X,[[.2,0,0],[0,.1,0],[.2,0,-.04]],atol=1.e-15)
 def test_eligibility(self):
  x=np.array([-.8,-.4,.4,.8]);y=np.array([1.,2.,.5,3]);j=(y>1).astype(int)
  q=moments(x,y,j);self.assertTrue(q.ok);self.assertEqual(q.m[0],.75)
  for z in [np.abs(x),np.sign(x),np.array([0.,-.1,.5,.8])]:self.assertFalse(moments(z,y,j).ok)
  self.assertFalse(moments(x,np.ones(4),np.zeros(4,int)).ok)
  np.testing.assert_allclose(signal(np.array([0.]),q,'C')[0],0,atol=1.e-15)
  np.testing.assert_equal(*signal(np.array([.9,-.9]),q,'U')[0])
 def test_personal(self):
  raw=panel();d=np.unique(raw.date.to_numpy('datetime64[D]'));name=NAMES[0]
  special=raw.ticker==name
  raw.loc[special&(raw.date==pd.Timestamp(d[88])),'rv']=0
  raw=raw[~(special&(raw.date==pd.Timestamp(d[79])))]
  o=series(raw,d[120]);o.valid[:,0]=(o.N[:,0]>0)&(o.q[:,0]>0)
  a,b,*_=sample673(o,d[110],0,5)
  self.assertTrue(np.all((a>88)|(b<88)))
  self.assertEqual(b[a==76].item(),83)
  self.assertTrue(np.all(b<110))
  o.q[83,0]=100;o.N[76,0]=100;o.total[76,0]=2200
  a,b,x,y,j=sample673(o,d[110],0,5);self.assertEqual(j[a==76].item(),0)
 def test_gap(self):
  raw=panel();raw.date=raw.date+pd.Timedelta(days=248)
  o=series(raw,np.datetime64('2015-03-15'));k=NAMES.index('IRAO')
  z=o.d.searchsorted(BAD);self.assertEqual(o.d[z],BAD)
  self.assertFalse(o.clean[z,k])
  a,b,*_=sample673(o,o.d[-1],k,22);self.assertFalse(np.any((a<=z)&(b>=z)))
 def test_price(self):
  T=np.arange(3*17*3,dtype=float).reshape(3,17,3)+1
  keys=pd.DataFrame([dict(branch='a',block='b',h=h,rule='XP',sha256=sha(T[:,:,l]),days=3) for l,h in enumerate(H)]).set_index(['branch','block','h','rule'])
  verifyprice(T,np.arange(3),('a','b'),keys)
  with self.assertRaises(AssertionError):verifyprice(T[::-1],np.arange(3),('a','b'),keys)
 def test_history(self):
  raw=panel();d=np.unique(raw.date.to_numpy('datetime64[D]'));days=d[165:199]
  price=np.full((len(days),17),.002)
  obs=series(raw,d[-1])
  pairs,laws,X=compute(obs,days,1,price)
  self.assertTrue(all(q.ok for q in laws))
  nxt=raw.copy();nxt.loc[nxt.date>=pd.Timestamp(days[-1]),'rv']*=1e4
  for s in [nxt,raw[raw.date<pd.Timestamp(days[-1])]]:
   p,_,Y=compute(series(s,d[-1]),days,1,price)
   np.testing.assert_array_equal(X,Y)
   for a,b in zip(p,pairs):
    for x,y in zip(a,b):np.testing.assert_equal(x,y)
  scaled=raw.copy();scaled.rv=np.rint(raw.rv*1e12)*8.e-12
  _,_,z=compute(series(scaled,d[-1]),days,1,price*8)
  np.testing.assert_allclose(z,X,atol=1.e-13)
  mem=[[pairs_for(axis(raw),days,X,j,1,price) for j in range(3)]]
  fit=regress(mem,days[-1]+1)
  F,_=forecasts(np.ones((len(days),17,5)),X,fit)
  self.assertTrue(np.isfinite(F).all())
if __name__=='__main__':unittest.main()
