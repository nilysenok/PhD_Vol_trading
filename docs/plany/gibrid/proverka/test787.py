from core787 import *
import unittest,itertools
class Test(unittest.TestCase):
 def test_signs(self):
  v=[1,2,3,4,0,2,1,1]
  rows=[];q=sum(k*k for k in v)
  for sig in itertools.product((-1,1),repeat=len(v)):
   a=[x*y for x,y in zip(v,sig)]
   cols=[a[:4],a[4:6],a[6:7],a[7:]]
   z=analytic(cols,q)
   rows.append([*z,[sig[j]*sig[k] for j,k in itertools.combinations(range(len(v)),2)]])
  vals=np.array([r[:-1] for r in rows]);pairs=np.array([r[-1] for r in rows])
  A,B,C,D,P2,S2,RP,RS,f,p,s=vals.T
  for x in [p,s,p*s,p*p-RP,s*s-RS,B-A,C-B]:assert abs(x.mean())<=1.e-11
  for x in [p,s]:assert np.max(abs((pairs*x[:,None]).mean(0)))<=1e-11
  assert RP.min()>0 and RS.min()>0
 def test_sphere(self):
  for n in range(1,14):assert sphere(n,0)==1
  for e in [0,.5,1]:assert abs(sphere(1,e)-math.cos(math.sqrt(e)))<1e-14
  cols=[[1]*13,[1]*12,[1]*13,[1]*12]
  a=analytic(cols,50);b=analytic(cols,50,True)
  assert max(abs(x-y) for x,y in zip(a,b))<1e-13
  assert a[0]<math.exp(-.5)
 def test_incomplete(self):
  row=[None]*50
  assert not any(one(row,0))
  row[0]=0;row[4]=1
  x=one(row,10);assert x[3:6]==[2,1,U] and not any(x[15:])
  for i in [13,25,38]:row[i]=1
  z=one(row,10);assert z[-2]==0 and z[-1]!=0
  row[1]=1;row[5]=7;row[8]=-3
  y=one(row,100)
  assert one([-k if k is not None else None for k in row],100)==y
  row[1],row[5]=row[5],row[1];assert one(row,100)==y
 def test_truncate(self):
  ds=BAD+np.arange(-5,5)
  z=[(50,[1]*50) for u in ds]
  r=compute(ds,z,'IRAO',range(10))
  assert not r[5].any()
  z[4:]=[(0,[None]*50)]*6
  np.testing.assert_equal(r[:4],compute(ds,z,'IRAO',range(4)))
  np.testing.assert_equal(r[:4],compute(ds[:4],z[:4],'IRAO',range(4)))
  assert not query([(ds,r)],ds[:1]).any()
if __name__=='__main__':unittest.main()
