from core660 import *
from test654 import Interpolate,Flow,Tetrad,Ordered,Marginals,Online,unittest
import itertools
class Tail(unittest.TestCase):
 def test_order(self):
  r=np.array([.3,-1.,-.3,0.,.9,-1.])
  for n in range(4,len(r)+1):
   allrows=np.asarray([day(np.r_[r[0],p])[0] for p in itertools.permutations(r[1:n])])
   b=allrows[:,:18].reshape(len(allrows),3,6)
   np.testing.assert_allclose(b[:,:,0],b[:,:,2]-b[:,:,4])
   np.testing.assert_allclose(b[:,:,0].mean(0),0.,atol=1.e-13)
   np.testing.assert_allclose(b[:,:,1].mean(0),0.,atol=1.e-13)
   np.testing.assert_allclose(b[:,:,4],np.tile(b[0,:,4],(len(b),1)))
  assert np.mean(b[:,0,3])>max(0.,1-b[0,:2,4].sum())
 def test_alternating(self):
  f,g=day(np.array([-1.,1.,-1.,1.,-1.]))
  np.testing.assert_allclose(f[[0,6,12]],0.)
  self.assertEqual(f[17],.6)
  x=day(np.array([-1.,-1.,-1.,-1.]))[0]
  np.testing.assert_array_equal(x[:5],x[12:17])
 def test_short(self):
  for r in [np.zeros(6),np.array([]),np.arange(3.)]:
   f,a=day(r);assert not f.any() and a[0]==len(r)
  f,a=day(np.arange(4.),True);assert not f.any() and a[0]==4
 def test_time(self):
  t=np.datetime64('2015-01-19T10:00')+np.arange(15)*np.timedelta64(10,'m')+(np.arange(15)//5)*np.timedelta64(1,'D')
  p=np.arange(15.)+1;op=p.copy()
  d,r=trace(t,op,p)
  assert len(d)==14 and d[4]==BAD and r[4]==np.log(6/5)
  f,g=day(r[d==BAD]);assert g[0]==5 and g[5]==r[4]**2
  earlier=trace(t[:10],op[:10],p[:10])[1]
  p[10:]*=124
  np.testing.assert_array_equal(earlier,trace(t,op,p)[1][:9])
  p[5]=0.
  self.assertRaises(AssertionError,trace,t,op,p)
 def test_control(self):
  for c in 'SVA':
   z=dict.fromkeys(RULES,1.)
   z[c+'R']=.5;z[('VE' if c=='S' else 'SK')]=0.
   assert winner(z,c)
   for k in RULES[:5]+[c+i for i in 'LEGUC']:
    z0=z.copy();z0[k]=.45
    assert not winner(z0,c)
 def test_change(self):
  u=np.array([2.,-3.,-4.,3.,1.,-1.])
  f,g=day(u)
  p=day(u[[0,1,3,5,2,4]])[0]
  q=day(u[[0,2,4,1,3,5]])[0]
  np.testing.assert_allclose(f[[1,13]],p[[0,12]])
  self.assertAlmostEqual(f[7],q[6])
  self.assertNotEqual(f[0],f[1])
if __name__=='__main__':unittest.main()
