from math762 import *
import unittest
class Test(unittest.TestCase):
 def test_limit(self):
  for y in [2017,2019,2025,2026]:
   with self.assertRaises(ValueError):filters(y)
  for y in [2016,2018]:self.assertEqual(filters(y)[1][-1].year,y+1)
 def test_marks(self):
  a=[4,5,0,1,-2,0,3,-4,-1,0,1,2,None,0,1,2]
  self.assertEqual(list(spans(a)),[(3,5),(6,9)])
  self.assertEqual(list(spans([0,2,None,3,0])),[])
  self.assertEqual(list(spans([0]*50)),[])
  self.assertEqual(daily([(0,[0]*50,0)],0),[50,50]+[0]*19)
 def test_profile(self):
  self.assertGreater(energies([1,-3])[2],0)
  self.assertGreater(energies([1,-3])[1],0)
  for x in [[1,-2],[2,1,-4]]:self.assertEqual(sync(x,[1,5,19][:len(x)]),0)
  r=[3,-2,6,-5]
  self.assertEqual(sync(r,[4,5,6,7]),0)
  self.assertNotEqual(sync(r,[4,4,12,7]),0)
  a=[(74,[0,*r,0],33)]+[(100,[None,1,1,3,2,None],22)]*9+[(40,[None]*6,22)]
  b=daily(a,0)
  self.assertEqual(b[4:8],[1,0,0,1]);self.assertNotEqual(b[14],0)
  self.assertEqual(daily(a[:9],0)[5],1)
  self.assertEqual(daily([a[0]]+[(0,[0]*6,2)]*9,0)[6],1)
  self.assertEqual(daily([(148,a[0][1],33)],0)[10],S//2)
 def test_sessions(self):
  d=np.arange(80).astype('datetime64[D]')+np.timedelta64(16000,'D')
  t=(d[:,None]+np.arange(600,1101,10)*np.timedelta64(1,'m')).ravel()
  p=np.tile([1.,1.,1.1,1.3,1.3]+[1.4]*46,80)
  def compute(n):
   book=collect(d[:n],t[:51*n],p[:51*n],np.ones(n),'AFLT')
   return history([book],d[:n])
  a=query(compute(80),d[[0,31]])
  self.assertFalse(a[0].any())
  p[51*31:]=8
  np.testing.assert_equal(query(compute(31),d[[0,31]]),a)
  np.testing.assert_equal(query(compute(80),d[[0,31]]),a)
  q=prices(d[:2],t[:102],p[:102]);self.assertGreater(q[1][0],q[0][0])
  self.assertIsNone(prices(d[:1],np.delete(t[:51],3),np.delete(p[:51],3))[0][1][2])
 def test_bad(self):
  d=BAD+np.arange(-30,25)
  self.assertEqual(list(normal(d,np.ones(len(d)),'IRAO'))[31:53],[0]*22)
  self.assertEqual(one([{BAD:(2,[1,1],1)}],BAD),[[0]*21])
if __name__=='__main__':unittest.main()
