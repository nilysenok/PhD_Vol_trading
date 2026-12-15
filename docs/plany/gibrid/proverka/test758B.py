from core758 import *
from test757 import Test
import unittest
class Checks(unittest.TestCase):
 def test_shape(self):
  z=[DQ(0)]*8
  z[0]=DQ('.8')
  a=features([DQ('.3'),*z],0)
  assert a==(.3,.1,0.,-.3)
  z[:2]=[DQ('.4')]*2
  b=features([DQ('.3'),*z],0)
  assert b[2]==4/7 and b[3]>0 and a[1]==b[1]
  assert features([DQ('.5'),*z],0)[1:3]==b[1:3]
  z[:2]=[DQ('.7'),DQ('.1')]
  assert features([DQ('.3'),*z],0)[3]<0
  z=[DQ('.1')]*8
  assert features([DQ('.2'),*z],0)==(.2,.1,1.,.2)
  assert features([DQ('.2'),None,*z[1:]],0) is None
 def test_trim(self):
  s=np.array([70,75],dtype='datetime64[D]')
  a=[(np.arange(100).astype('datetime64[D]'),np.arange(100)*1.e-12) for _ in NAMES]
  a[3][1][63]=np.nan
  z=windows(a,s,22);d,x,r=panel(a,s,22,z,{})
  assert d[0,0,0,0,1]==69 and d[0,0,1,0,1]==64
  assert d[0,0,0,3,1]==-1 and not r[0,3] and r[0,0]
  for j,t in enumerate(s):
   for b in [[(u[u<t],v[u<t]) for u,v in a],[(u,np.where(u>=t,np.nan,v)) for u,v in a]]:
    out=panel(b,s[[j]],22,windows(b,s[[j]],22),{})
    for k,item in enumerate([d,x,r]):np.testing.assert_equal(out[k][0],item[j])
 def test_personal(self):
  k=DQ('.076')
  assert step([],[],[],[],0)==0 and step([],[],[],[],k)==k
  assert step([DQ(0)],[k],[k],[1],k)==k
  co=[DQ(j)/200 for j in range(18)]
  p=([[DQ(0)]*3]*2,[[co,co]]*3)
  b=apply(np.ones((2,4)),0,p)
  assert b[2:6]==[0,.005,.085,.005]
  u,v=b[3:5];y=1.5
  self.assertAlmostEqual(np.log1p(u)-y*u-(np.log1p(v)-y*v),y*(v-u)+np.log1p(u)-np.log1p(v))
if __name__=='__main__':unittest.main()
