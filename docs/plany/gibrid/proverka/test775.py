from run775 import *
from test774 import sample,d
import unittest
class Test(unittest.TestCase):
 def test_rank(self):
  assert spectral(mp.eye(2))==(2,1,1.,1.)
  assert spectral(mp.ones(2))==(1,1,1.,0.)
  assert all(t['rank']==0 for t in geo(np.zeros((1,1,55),dtype='int64')))
 def test_swap(self):
  def one0(v):return one(sample(v),d)[0]
  a=one0([1,3,7,9]);b=one0([1,7,3,9])
  assert a[45:49]==[b[45],b[47],b[46],b[48]]
  v=np.array([[a,b]])
  assert features(v)[0,16]==b[53]
  assert all(t['rms']==0 for t in geo(v) if t['strong']==2)
 def test_empty(self):
  c,f,m=counts([])
  assert not any(c[0][j] for j in ('n','r','tail')) and m['days']==0 and f['a']['p_min']==0
 def test_dates(self):
  s=d+np.arange(4);q,r=s[1:3]
  hs=[]
  for days in [s,s[[0,2,3]]]:
   f=np.zeros((len(days),55),int);f[:,43]=unit
   hs.append((days,f))
  u=query(hs,s)
  for ds,t in hs:t[1:,0]=1
  np.testing.assert_equal(u[:2],query(hs,s[:2]))
  np.testing.assert_equal(u[:2],query([(ds[:1],t[:1]) for ds,t in hs],s[:2]))
  u[0,:,0]=1;u[0,:,52]=[1,-1]
  v=np.array([[q,r],[r,r],[s[3],s[3]],[s[3],s[3]]])
  x=np.array([[3.,2.],[0,0],[0,0],[0,0]])
  z=extract(s,v,x,x>0,1,u,hs,np.ones_like(x))
  with self.assertRaises(AssertionError):counts([z],names=['x','y'],cut=r)
  c,f,m=counts([z],names=['x','y'],cut=r+1)
  assert c[0]['t0']==3 and c[1]['r0']==2 and c[1]['tail']==0
  assert m['days']==1 and f['a']['p_days']==f['a']['n_days']==1 and f['a']['p_min']==0
if __name__=='__main__':unittest.main()
