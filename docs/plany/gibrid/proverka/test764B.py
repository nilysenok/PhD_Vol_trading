from core764B import *
import unittest
class Test(unittest.TestCase):
 def test_codes(self):
  before=rules[:5]+[s.replace('_','') for s in rules[5:]]
  self.assertEqual(len(set(before)),25)
  self.assertEqual(set(before[:5])&set(before[5:]),{'XP'})
  self.assertEqual(before.count('XP'),2)
  unique()
 def test_matrix(self):
  k=np.array(kernel('J'))
  np.testing.assert_allclose(np.linalg.eigvalsh(k),[1]*32+[4]*16+[18]*2+[72],atol=1.e-11)
  for mode in 'JHN':
   t=np.array(kernel(mode))
   for j in range(51):
    for i in range(51):
     self.assertEqual(t[i,j],k[i,j] if mode=='J' or (mode=='H' and i//17==j//17) or (mode=='N' and i%17==j%17) else 0)
   np.testing.assert_allclose(np.einsum('ij,jk->ik',t,np.array(precision(mode),float)),np.eye(51)*22,atol=1.e-12)
 def test_weights(self):
  v=np.ones((3,17,3),bool);v[0,0,1]=False;v[1,:,2]=False
  self.assertEqual(mass(v).tolist(),[[51,48,51],[34,34,0],[51]*3])
  self.assertEqual(mass(shared(v)).tolist(),[[48]*3,[0]*3,[51]*3])
  self.assertEqual(shared(v).sum(),99)
  with self.assertRaises(AssertionError):validate(5,[4,5])
  validate(5,[4,3,1])
 def test_transfer(self):
  a=[DQ(1)]+[DQ(0)]*50;b=a.copy()
  t=solve(a,b)
  self.assertGreater(t[17],0);self.assertEqual(solve(a,b,'H')[17],0)
  self.assertEqual(solve(a,b,'N')[1],0)
  self.assertEqual(action(t[0],S,DQ('0.001')),.5)
  self.assertEqual(action(-t[0],S,DQ('0.001')),-.5)
 def test_inversion(self):
  x=np.arange(102).reshape(1,17,6)
  rows=[(4,i,x[0,i%17].tolist(),DQ(i-20),51) for i in range(51)]
  inv=[(d,i,[-v for v in a],r,w) for d,i,a,r,w in rows]
  models=[train(r,r,6) for r in [rows,inv,[]]]
  for j in range(3):
   a=predict(models[0],x,j);b=predict(models[1],-x,j)
   np.testing.assert_equal(a,b);self.assertFalse(predict(models[2],x,j).any())
   for p in range(0,21,7):np.testing.assert_equal(a[:,:,p],a[:,:,p+6])
 def test_days(self):
  d=np.arange(50)
  a=np.zeros((50,21),int);b=np.zeros((50,16),int)
  a[:,2]=1;a[:,12]=d
  z=readout([(d,a)],[(d,b)],np.array([35]))
  a[35:]=7
  for left,right in zip(z,readout([(d[:35],a[:35])],[(d[:35],b[:35])],np.array([35]))):np.testing.assert_equal(left,right)
  self.assertEqual(readout([(d,a)],[(d,b)],np.array([35]))[-1][0,0,0],34)
  y=np.ones((1,17,3));v=np.zeros_like(y);y[0,0,1]=9;m=y==1;f=np.ones_like(y);x=np.ones((1,17,6),int)
  self.assertEqual(len(pack(d,v,m,y,f,x,True)),48)
  self.assertEqual(len(pack(d,v,m,y,f,x,False)),50)
  y[0,0,1]=44
  self.assertTrue(all(not t[-2] for t in pack(d,v,m,y,f,x,True)))
if __name__=='__main__':unittest.main()
