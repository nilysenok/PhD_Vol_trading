from core773 import *
from core771 import codes
import unittest
class Verify(unittest.TestCase):
 def test_limit(self):
  I=mp.eye(2);v=mp.matrix([100,0])
  t,z=solve(100,I,v,-v)
  assert mp.norm(t)<.25 and z['bound']<0<z['ideal']
  w,g=solve(100,I,-v,-v)
  assert t==-w and g['bound']>=g['ideal']
  assert solve(1,0*I,v*0,v*0)[1]['bound']==0
 def test_empty(self):
  z=np.zeros((4,17,25),int);f=np.ones((4,17))*2
  pred,b,p=issue(z,f,[[]]*17,False)
  assert (pred==2).all() and not b.any() and all(t['mu']==1 and not t['actions'] for t in p)
  assert len(set(rules))==18
 def test_mirror(self):
  obs=[(j,codes([j*U//10]*16),U*(3+j)) for j in (-1,0,1)]
  x=np.zeros((4,1,25),dtype=int);x[:3,0,:22]=[z for _,z,_ in obs]
  f=np.ones((4,1))*2
  a,b,p=issue(x,f,[obs],True)
  assert not b[3].any() and (a[3]==2).all()
  assert (a[:3,:,0]==6).all() and (b[:,:,2]==0).all()
  np.testing.assert_equal(a[:,:,1],a[:,:,0]/(1+b[:,:,0]))
  np.testing.assert_equal(a[:,:,3],a[:,:,0]/(1-b[:,:,0]))
  np.testing.assert_equal(a[:,:,2],f/(1+b[:,:,0]))
  x[-1]=x[0];f[-1]=100
  np.testing.assert_equal(a[:-1],issue(x[:-1],f[:-1],[obs],True)[0])
  np.testing.assert_equal(a[:-1],issue(x,f,[obs],True)[0][:-1])
if __name__=='__main__':unittest.main()
