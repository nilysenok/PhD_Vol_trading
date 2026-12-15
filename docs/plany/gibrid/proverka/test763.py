from core763 import *
from test762B import Test as GridTests
import unittest
class Test(unittest.TestCase):
 def test_window(self):
  ds=BAD+np.arange(-21,4)
  def sample(k):return {d:(1,([1] if j<k else [None])+[0]*49,2) for j,d in enumerate(ds)}
  a=sample(11)
  self.assertIsNone(profile(a)[ds[21]][0]);self.assertEqual(profile(a)[ds[22]][0],S)
  self.assertIsNone(profile(a)[ds[23]][0])
  self.assertIsNone(profile(sample(10))[ds[22]][0])
  b=sample(22)
  self.assertEqual(profile(b)[ds[22]][0],S)
  b[BAD]=(1,[0]*50,2)
  self.assertEqual(profile(b)[ds[22]][0],S)
  self.assertEqual(profile(b)[ds[22]][1],0)
 def test_shape(self):
  row=[0,1,-1,0,1,-2,3,-1,0]
  t=[(40,row,1)]*11
  a=[[3]*9 for _ in t]
  saved=[v[:] for v in a]
  z=add(t,a,0,np.datetime64('2015-03-03'))
  self.assertEqual(z[0],1);self.assertEqual(z[9],0);self.assertEqual(saved,a)
  a[1][5]=None
  self.assertEqual(add(t,a,0,np.datetime64('2015-03-03'))[0],0)
  self.assertEqual(add([(2,[0,1,-1,0],1)],[[1]*4],0,BAD+1)[3],S//2)
  self.assertEqual(add([(2,[0,1,1,0],1)],[[1]*4],0,BAD+1)[3],0)
 def test_flip(self):
  x=F(1,3);q=F(-1,5)
  self.assertEqual((x+q)**2,(-x-q)**2);self.assertNotEqual((x+q)**2,(x-q)**2)
  self.assertEqual(energies([1,1,-3])[3],2*energies([1,1,-3])[1])
 def test_cold(self):
  a=np.zeros((2,1,21),int);b=np.zeros((2,1,16),int)
  self.assertTrue(all(k==0 for _,_,k,_ in geometry(a,b)))
  a[:,:,2]=1
  self.assertTrue(all(r[0]==r[1] and r[3]==0 for _,_,_,r in geometry(a,b)))
 def test_matrix(self):
  g=mp.matrix([[3,2,1],[2,4,0],[1,0,4]])
  z=certify(g)
  self.assertIsNotNone(z)
  for ix in [[0,2],[0,1,2]]:
   self.assertEqual(project(g,z,ix),project(g,None,ix))
 def test_prefix(self):
  d=BAD+np.arange(100)
  book={k:(7,[0,1,-2,1,1,0]+[0]*44,3) for k in d}
  u=measure([book]*10,d)
  v=measure([{i:z for i,z in book.items() if i<d[70]}]*10,d[:70])
  np.testing.assert_equal(ask(u,d[[70]]),ask(v,d[[70]]))
  book[d[70]]=(2,[0,1,1,0]+[0]*46,1)
  np.testing.assert_equal(ask(measure([book]*10,d),d[[70]]),ask(v,d[[70]]))
if __name__=='__main__':unittest.main()
