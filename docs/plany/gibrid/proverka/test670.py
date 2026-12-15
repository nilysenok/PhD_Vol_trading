from core670 import *
import unittest
class Attribution(unittest.TestCase):
 def setUp(self):
  self.xp=np.arange(1.,181.).reshape(4,15,3)
  self.m=np.full((4,15),1.e12)
 def test_odd_even(self):
  self.m[1,-1]=-1
  t,repl=anchors(self.xp,self.m,0)
  self.assertFalse(repl.any())
  self.assertEqual(t[0,0,2],23.5)
  self.assertEqual(t[1,0,2],67)
  self.assertEqual(t[0,0,1],np.sqrt(6))
  self.assertTrue(np.all(t[1,-1]==self.xp[1,-1,0]))
 def test_limit(self):
  self.m[1,8:]=-1;self.m[2,9:]=-1
  t,repl=anchors(self.xp,self.m,0)
  self.assertEqual(repl.sum(),8)
  self.assertTrue(np.all(t[1,:,2]==self.xp[1,:,0]))
 def test_no_self(self):
  x=self.xp.copy();x[:,7,:]*=400
  for j in range(3):np.testing.assert_array_equal(anchors(x,self.m,j)[0][:,7,2],anchors(self.xp,self.m,j)[0][:,7,2])
 def test_missing(self):
  self.xp[0,2,1]=np.nan
  with self.assertRaises(AssertionError):anchors(self.xp,self.m,0)
 def test_hull(self):
  u=np.array([[1.,-2,0],[0.,3,-2],[-2,1.,1],[-1.,2.,3]])
  rows=np.zeros((2,2,8));rows[:,:,3:6]=u.reshape(2,2,3)
  v=aggregate(rows,np.ones((2,2),bool))
  for group,n in zip(['all','day','row'],[1,2,4]):
   vals=[sum(u[j,k[j*n//4]] for j in range(4)) for k in product(range(3),repeat=n)]
   self.assertEqual((min(vals),max(vals)),(v['lo_'+group],v['hi_'+group]))
  for k in ['lo','hi']:self.assertEqual(len(set(v[k+'_'+g] for g in ['all','day','row'])),3)
 def test_sign(self):
  f=np.ones((2,3));g=np.array([[.8,1,1.2],[1,1,1.]])
  y=np.array([[2.,.5,3],[0,np.nan,1.]])
  x=terms(f,g,np.ones((2,3,3)),y)
  self.assertTrue(np.all(x[0,[0,2],6]>0))
  self.assertFalse(x[0,1].any() or x[1].any())
  l=lambda a:2/a-1-np.log(2/a)
  self.assertAlmostEqual(x[0,0,7],(l(1)-l(.8))/3)
  r=aggregate(x,y>0)
  self.assertEqual(r['lo_row'],r['hi_all'])
  s=aggregate(x,np.isfinite(y));self.assertEqual(s['D'],r['D'])
 def test_prefix(self):
  for j in range(3):
   full=anchors(self.xp,self.m,j)[0]
   alt=self.xp.copy();alt[2:]*=30
   np.testing.assert_array_equal(full[:2],anchors(alt,self.m,j)[0][:2])
   np.testing.assert_array_equal(full[:2],anchors(alt[:2],self.m[:2],j)[0])
   f=alt[:,:,j];g=f/1.1
   for y in (f,np.where(np.arange(4)[:,None]<2,f,f*40)):
    terms(f,g,full,y)
    np.testing.assert_array_equal(full,anchors(self.xp,self.m,j)[0])
if __name__=='__main__':unittest.main()
