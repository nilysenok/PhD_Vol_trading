from core677 import *
from test671 import panel
from core675 import donors
import unittest
from itertools import combinations
class Checks(unittest.TestCase):
 def test_direct(self):
  q=np.random.default_rng(42).integers(1,100,size=(17,22))
  got,_,_=profiles(q);p=q/q.sum(1,keepdims=True)
  def one(i,j):
   w=p[i]*p[j]
   return [2*fsum(a*b for a,b in combinations(w,2)),fsum(w),fsum(w)**2,fsum(w*w)]
  for i in range(17):
   ids=[j for j in range(17) if j!=i]
   expected=np.stack([one(i,i),np.mean([one(i,j) for j in ids],0),np.mean([one(j,k) for j,k in combinations(ids,2)],0)],-1)
   np.testing.assert_allclose(got[i],expected.ravel(),atol=1.e-15)
 def test_tied(self):
  for n in (1,2,22):
   x=collisions(np.r_[np.full(n,1/n**2),np.zeros(22-n)])[0]
   self.assertAlmostEqual(x[0]/x[2],1-1/n)
  np.testing.assert_equal(collisions(np.zeros(22))[0],np.zeros(4))
 def test_strength(self):
  q=np.ones((9,22),int);q[0,:3]=[1,4,4];q[1,:3]=[2,2,5]
  r,_,_=profiles(q)
  self.assertAlmostEqual(r[0,3],r[1,3]);self.assertAlmostEqual(r[0,0]-r[1,0],144/28**4)
 def test_distinct(self):
  a=np.zeros((3,22));a[0]=1/22;a[1,0]=a[2,1]=1
  self.assertEqual(profiles(a)[0][0,1],0)
  a[1:]=a[1:].mean(0);self.assertGreater(profiles(a)[0][0,1],0)
 def test_permutation(self):
  q=np.random.default_rng(3).integers(1,100,size=(17,22))
  np.testing.assert_allclose(profiles(q)[0],profiles(q[::-1,::-1])[0][::-1],atol=1.e-15)
 def test_donors(self):
  raw=panel();d=np.unique(raw.date.to_numpy('datetime64[D]'))
  raw=raw[~(((raw.ticker==NAMES[0])&(raw.date==pd.Timestamp(d[110])))|((raw.ticker==NAMES[1])&(raw.date==pd.Timestamp(d[120])))|((raw.ticker==NAMES[2])&(raw.date==pd.Timestamp(d[113]))))]
  o=series(raw,d[125])
  x,b,ok,m=donors(o,0,np.array([120]))
  self.assertEqual(windows(o,np.array([120]))[0][0,0,13],m[0])
  self.assertEqual(m[0],2**17-1-1-4)
  self.assertEqual(ok.sum(),15)
  np.testing.assert_equal(b[0,0],o.q[np.r_[97:110,111:120],1])
  o.q[:,0]*=2
  np.testing.assert_equal(donors(o,0,np.array([120]))[1],b)
 def test_break(self):
  raw=panel();raw.date+=pd.Timedelta(days=248)
  o=series(raw,np.datetime64('2015-03-15'));k=NAMES.index('IRAO')
  j=o.d.searchsorted(BAD)
  x,b,ok,m=donors(o,0,np.array([j,j+1,j+22,j+23]))
  np.testing.assert_equal(ok[:,k-1],[True,False,False,True])
 def test_history(self):
  raw=panel();d=np.unique(raw.date.to_numpy('datetime64[D]'));days=d[165:199]
  price=np.full((len(days),17),.002);obs=series(raw,d[-1])
  pairs,laws,X,V=cohort(obs,days,1,price)
  self.assertTrue(all(q.ok for q in laws))
  nxt=raw.copy();nxt.loc[nxt.date>=pd.Timestamp(days[-1]),'rv']*=1e4
  for s in [nxt,raw[raw.date<pd.Timestamp(days[-1])]]:
   p,_,Y,_=cohort(series(s,d[-1]),days,1,price)
   np.testing.assert_array_equal(X,Y)
   for a,b in zip(p,pairs):
    for x,y in zip(a,b):np.testing.assert_equal(x,y)
  mem=[[pairs_for(axis(raw),days,X,j,1,price) for j in range(3)]]
  fit=regress(mem,days[-1]+1)
  F,_=forecasts(np.ones((len(days),17,5)),X,fit)
  self.assertTrue(np.isfinite(F).all())
if __name__=='__main__':unittest.main()
