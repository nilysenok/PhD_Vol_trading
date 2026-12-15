from core676 import *
from test671 import panel
import unittest
from itertools import permutations
def full(x,b):
 return profiles(x[None,:],b[None,:,:],np.ones((1,len(b)),bool))[0][0]
class Checks(unittest.TestCase):
 def test_direct(self):
  rng=np.random.default_rng(42)
  for n in (8,15,16):
   rows=rng.integers(1,31,size=(n+1,22))
   p=rows/rows.sum(1,keepdims=True);z=p-1/22
   d=z/np.sqrt((z*z).sum(1,keepdims=True))
   r=full(rows[0],rows[1:])
   S=fsum((d[0]*d[j]).sum() for j in range(1,n+1))/n
   V=H=0.
   for i,j in permutations(range(1,n+1),2):
    V+=(d[i]*d[j]).sum()
    H+=(p[0]*p[i]*p[j]).sum()
   np.testing.assert_allclose(r[:3],[S,V/(n*(n-1)),H/(n*(n-1))],atol=1.e-15)
 def test_tied(self):
  z=np.ones(22,int)
  x=full(z,np.tile(z,(16,1)))
  np.testing.assert_equal(x[:2],[0.,0.]);self.assertAlmostEqual(x[2],1/484)
  q=z.copy();q[0]=10
  r=full(q,np.stack([q,z]))
  self.assertAlmostEqual(r[0],.5);self.assertEqual(r[1],0)
  with self.assertRaises(AssertionError):direction(q,np.zeros_like(q,dtype=float))
 def test_strength(self):
  a=np.arange(1,23,dtype=int)
  for k in (1,9,180):
   w=k*a+22
   r=full(w,np.stack([a,w]))
   np.testing.assert_allclose(r[:2],1,atol=1.e-14)
 def test_distinct(self):
  q=np.full((17,22),3)
  q[:3,:4]+=np.array([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])
  r=full(q[0],q[1:]);p=q/q.sum(1,keepdims=True)
  q[2,:4]=6-q[2,:4]
  t=full(q[0],q[1:]);v=q/q.sum(1,keepdims=True)
  np.testing.assert_allclose(np.einsum('ij,kj->ik',p,p),np.einsum('ij,kj->ik',v,v))
  self.assertTrue(r[5]>0>t[5]);self.assertAlmostEqual(r[5],4/66**3/120,places=14)
  self.assertGreater(r[2],t[2])
 def test_permutation(self):
  rows=np.random.default_rng(3).integers(1,100,size=(17,22))
  r=full(rows[0],rows[1:])
  q=rows[:,::-1];np.testing.assert_allclose(r,full(q[0],q[1:]),atol=1.e-15)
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
