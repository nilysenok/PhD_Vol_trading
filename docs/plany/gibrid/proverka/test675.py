from core675 import *
from test671 import panel
from itertools import permutations,product
import unittest
def evalset(x,b):
 return profiles(np.array(x)[None,:],np.array(b)[None,:,:],np.ones((1,len(b)),bool))[0]
class Checks(unittest.TestCase):
 def test_equal(self):
  q=np.array([9,7,3,1])
  e=np.full_like(q,5)
  a=evalset(q,[q,q]);b=evalset(q,[e,e]);c=evalset(e,[q,q])
  self.assertEqual(a[1],0);self.assertEqual(b[0],0)
  self.assertEqual(c[0],c[1]);self.assertEqual(c[3],-2*c[0])
  for z in [a,b,c]:self.assertAlmostEqual(z[4],.25+z[0]+z[1]+z[3])
 def test_mass(self):
  q=np.array([[8,8,8,1],[9,8,8,1],[9,1,1,1],[2,2,2,2]])
  np.testing.assert_allclose(marks(q).sum(1),2)
  np.testing.assert_equal(marks(q)[1],[1,.5,.5,0])
  np.testing.assert_equal(marks(q)[-1],[.5]*4)
 def test_same_m(self):
  p=[8,7,1,1]
  x=evalset(p,[[8,7,1,2],[1,2,8,7]])
  y=evalset(p,[[4,4,4,4],[4,4,4,4]])
  np.testing.assert_allclose(x[[0,1,4]],y[[0,1,4]])
  self.assertNotEqual(x[2],y[2])
  a=evalset(p,[p,p]);b=evalset(p,[p,p[::-1]])
  self.assertEqual(a[4],b[4]);self.assertEqual(a[5],b[5])
  self.assertGreater(a[2],b[2])
 def test_exchange(self):
  q=np.array([8,3,3,1])
  z=np.asarray([evalset(q,b)[2] for b in product(permutations(q),repeat=2)])
  self.assertAlmostEqual(fsum(z)/len(z),0)
 def test_rotation(self):
  x=np.arange(16*22).reshape(1,16,22)+1
  for i,q in enumerate(shift(x)[0]):np.testing.assert_equal(q,np.roll(x[0,i],i+1))
  ok=np.ones((1,16),bool);ok[:,3]=False
  v=profiles(x[:,0],x,ok);p=np.arange(22)[::-1]
  np.testing.assert_allclose(v,profiles(x[:,0,p],x[:,:,p],ok),atol=1.e-14)
 def test_donors(self):
  raw=panel();d=np.unique(raw.date.to_numpy('datetime64[D]'))
  raw=raw[~(((raw.ticker==NAMES[0])&(raw.date==pd.Timestamp(d[110])))|((raw.ticker==NAMES[1])&(raw.date==pd.Timestamp(d[120])))|((raw.ticker==NAMES[2])&(raw.date==pd.Timestamp(d[113]))))]
  o=series(raw,d[125])
  x,b,ok,m=donors(o,0,np.array([120]))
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
