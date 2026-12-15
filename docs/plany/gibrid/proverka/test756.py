from core756 import *
from fractions import Fraction
import unittest
def toy():
 ds=np.arange(80)
 return [(ds,np.ones(80)*1.e-12) for _ in NAMES]
class Test(unittest.TestCase):
 def test_shape(self):
  assert response(list(range(30)))==[0]*3
  assert response([j*j for j in range(30)])==[-22]*3
  assert response([int(j==23) for j in range(30)])==[0,22,0]
  assert response([int(j==24) for j in range(30)])==[0,-11,0]
 def test_limits(self):
  a=toy();s=np.arange(52);z=known(a,s)
  q,r=settled(a,s,z)
  assert q.shape==(52,17,4) and q[:,:,3].sum()==17 and q[22,4,3]==1
  assert r==dict(history=22*17,narrow=0,broken=0,young=29*17)
  a[3][1][24]=np.nan
  z=known(a,s)
  _,r=settled(a,s,z)
  assert r['broken']==1 and r['history']==22*17+23
 def test_exclusion(self):
  a=toy();s=np.arange(60);a[1][1][24]=2.e-12
  for i in range(2,10):a[i][1][24]=np.nan
  f=known(a,s)
  assert f[24,0,2]==8 and mark(f)[24,0].tolist()==[False,False,True]
  assert not mark(f)[24,1,2]
  a[1][1][25]=np.nan
  np.testing.assert_equal(known(a,s)[24],f[24])
  np.testing.assert_equal(known([(d[:25],y[:25]) for d,y in a],s[24:25])[0],f[24])
  assert not settled(a,s,f)[0][24,1,3]
  assert transform(f[24])[0][2]>0
  a[10][1][24]=np.nan
  assert known(a,s)[24,0,2]==7
 def test_exact(self):
  assert scaled(np.array([.5,1.5,2.5])*1.e-12)==[0,2,2]
  a=toy();a[1][1][24]=0.
  x=transform(known(a,np.array([24]))[0])
  assert x[1][1]>0 and x[1][0]==0 and x[0]==(0,0,0)
  assert abs((x[1][1]+1)**2-Q(22)/21)<Q('1e-60')
if __name__=='__main__':unittest.main()
