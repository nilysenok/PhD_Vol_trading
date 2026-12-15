from pre776 import *
import unittest
def item(a,b,c=0):return (1,[a,0,b,c,0,0,0])
class Test(unittest.TestCase):
 def test_half(self):
  p,m,r=rotate([item(20,0),item(1,3),item(5,0,2)])
  assert m==5 and r==2
  assert p[1][2:4]==[1,2] and p[2][2:4]==[2,0] and p[0][0]==20
  for x in [item(2,0),item(2,1,2)]:
   t,M,R=rotate([x]);assert t==[x[1]] and R==2*M
  t,M,R=rotate([item(0,1),item(0,0,2)])
  assert t[1][2:4]==[1,1]
 def test_fit(self):
  q=[T(1)/4,T(3)/4]+[T(0)]*5
  rows=[(0,T(1),T(i),[T(i-1)/4],q,[v*i for v in q]) for i in (1,2,3)]
  a,p=fit(rows,0,0,0);assert a['V']==a['Vn']==a['Vp']>0
  b,t=fit([(i,w,r,[-z[0]],v,h) for i,w,r,z,v,h in rows],0,0,0)
  assert t[2]==-p[2] and price(42,p)==price(-42,t)
  w=[T(1)/7]*7
  a,p=fit([(i,u,r,z,w,[x*r for x in w]) for i,u,r,z,v,h in rows],0,0,0)
  assert a['V']<1e-90
 def test_round(self):
  assert rn(1,8192)==122070312 and rn(3,8192)==366210938
 def test_dates(self):
  s=BAD+np.arange(4);z=np.ones((4,17,55),dtype='int64')
  hs=[(s,r) for r in z.transpose(1,0,2)]
  u=query(hs,s[:2]);assert not u[0].any()
  z[1:]=0
  np.testing.assert_equal(u,query(hs,s[:2]))
  np.testing.assert_equal(u,query([(d[:1],a[:1]) for d,a in hs],s[:2]))
  with self.assertRaises(AssertionError):ready([(s[:1],np.array([0]),s[1:2],np.array([True]),np.ones((1,3)))],s[1])
  assert not ready([],s[0])['active']
 def test_prices(self):
  assert len(set(rules))==27
  z=np.ones((1,17,55),dtype='int64');p=np.ones((1,17))
  assert (issue(z,p,[],False)[0]==1).all()
  ds=np.array([BAD,BAD+1]);v=np.full_like(p,ds[-1],dtype='datetime64[D]')
  rec=np.zeros((2,55),int);rec[:,43]=U
  t=list(batch(ds[:1],p>0,v,p*3,p,z,[(ds,rec)]*17))
  z[:,1:]=0
  f,r=issue(z,p,[t],True);assert (f[:,1:]==1).all() and (f[:,0]>1).all()
if __name__=='__main__':unittest.main()
