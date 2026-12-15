from core674 import *
from test671 import panel
import unittest
from itertools import permutations
class Tests(unittest.TestCase):
 def test_permutation(self):
  q=np.array(list(permutations((1,2,3,4,5))))
  H,a=split_time(q)
  np.testing.assert_equal(H,np.full(len(q),2))
  np.testing.assert_allclose(a[:,:4].mean(0),0,atol=1.e-15)
  mask=q>3
  for s in np.unique(mask,axis=0):
   rows=(mask==s).all(1)
   np.testing.assert_allclose(a[rows,1:3].mean(0),0,atol=1.e-15)
   self.assertEqual(np.ptp(a[rows,0]),0)
   for g,other in [(s,1),(~s,2)]:
    fixed=rows&(q[:,g]==q[rows][0,g]).all(1)
    self.assertEqual(np.ptp(a[fixed,other]),0)
 def test_reverse(self):
  x=np.arange(1,23,dtype=int)[None,:]
  y=split_time(x)[1]
  np.testing.assert_allclose(split_time(x[:,::-1])[1][:,:4],-y[:,:4],atol=1.e-15)
  np.testing.assert_equal(split_time(16*x)[1],y)
 def test_limits(self):
  x=np.ones((3,22),int)
  x[1,-1]=55;x[2,1:]=3
  h,y=split_time(x)
  np.testing.assert_equal(h,[0,1,21])
  np.testing.assert_equal(y[0,:4],np.zeros(4))
  np.testing.assert_equal(y[:,1:3],np.zeros((3,2)))
  x[0,0]=0
  with self.assertRaises(AssertionError):split_time(x)
 def test_gap(self):
  raw=panel();raw.date+=pd.Timedelta(days=248)
  raw=raw[~((raw.ticker==NAMES[0])&(raw.date==pd.Timestamp(BAD)))]
  o=series(raw,np.datetime64('2015-03-15'));k=NAMES.index('IRAO')
  j=o.d.searchsorted(BAD)
  self.assertFalse(o.valid[j:j+23,k].any())
  self.assertFalse(o.valid[j,0]);self.assertEqual(o.positions[0][j],j+1)
 def test_level(self):
  raw=panel();d=np.unique(raw.date.to_numpy('datetime64[D]'));days=d[165:199]
  price=np.full((len(days),17),.002);obs=series(raw,d[-1])
  _,_,X,V=timing(obs,days,1,price)
  obs.q[198-1,0]*=3
  _,_,Y,W=timing(obs,days,1,price)
  np.testing.assert_equal(V,W);self.assertNotEqual(X[-1,0,2],Y[-1,0,2])
 def test_history(self):
  raw=panel();d=np.unique(raw.date.to_numpy('datetime64[D]'));days=d[165:199]
  price=np.full((len(days),17),.002);obs=series(raw,d[-1])
  pairs,laws,X,V=timing(obs,days,1,price)
  self.assertTrue(all(q.ok for q in laws))
  nxt=raw.copy();nxt.loc[nxt.date>=pd.Timestamp(days[-1]),'rv']*=1e4
  for s in [nxt,raw[raw.date<pd.Timestamp(days[-1])]]:
   p,_,Y,_=timing(series(s,d[-1]),days,1,price)
   np.testing.assert_array_equal(X,Y)
   for a,b in zip(p,pairs):
    for x,y in zip(a,b):np.testing.assert_equal(x,y)
  mem=[[pairs_for(axis(raw),days,X,j,1,price) for j in range(3)]]
  fit=regress(mem,days[-1]+1)
  F,_=forecasts(np.ones((len(days),17,5)),X,fit)
  self.assertTrue(np.isfinite(F).all())
if __name__=='__main__':unittest.main()
