from core807 import *
import unittest
class Shape(unittest.TestCase):
 def test_ties(self):
  self.assertEqual(rounded(5,4),2);self.assertEqual(rounded(7,4),4)
  d=np.datetime64('2015-01-01')+np.arange(35)
  t=(d[:,None]+np.arange(600,1101,10).astype('timedelta64[m]')).ravel()
  p=np.tile(2.**np.arange(51),35);p[:51]=1.
  k=51+22;p[k]=0;a=p>0
  g=grid(d,t[a],p[a]);z=query(d,d,g)
  self.assertEqual(list(z[:4,1]),[0,1,0,2])
  self.assertEqual(z[20,1],0)
  self.assertEqual(z[25,1],2);self.assertEqual(z[26,1],3)
  self.assertFalse((keys(z[26:,4:])>z[26:,2,None]).any())
  for i in [3,20,26,34]:
   j=d<d[i];b=a&(t<d[i]);np.testing.assert_equal(z[i],query(d[[i]],d[j],grid(d[j],t[b],p[b]))[0])
   r=p.copy();r[t>=d[i]]=3
   np.testing.assert_equal(z[i],query(d,d,grid(d,t[a],r[a]))[i])
 def test_table(self):
  z=np.zeros((2,17,54),int);z[:,:,1]=3;z[:,:,3]=16;z[:,:,2]=5*10**11
  z[0,:,4:9]=[-2,-1,-1,-1,-1];z[1,:,4:9]=[2,-1,-1,-1,-1]
  z[0,:,5:9]=1
  v=metrics(z)
  np.testing.assert_equal(v[0,:,0:2],v[1,:,0:2]);self.assertTrue((v[0,:,2]>v[1,:,2]).all())
 def test_clock(self):
  g=np.random.default_rng(42)
  d=np.datetime64('2014-12-01')+np.arange(32)
  live=np.ones(32,bool);r=g.integers(-10,11,(32,50))
  bank=[(d,(live,r))]*10+[(d[:-3],(live[:-3],r[:-3]))]*7
  z=panel(d,bank);v=metrics(z)
  self.assertEqual(z[-1,0,3],9);self.assertEqual(z[-1,14,3],6)
  self.assertEqual(v[-1,14,5],0)
  self.assertTrue((v[:,:,5]!=v[:,:,6]).any())
  zz=z.copy();zz[:,:,4:]=z[:,:,4:].reshape(-1,17,5,10)[:,:,:,::-1].reshape(-1,17,50)
  np.testing.assert_allclose(metrics(zz)[:,:,4],-v[:,:,4],atol=1.e-14)
  z[:,:,4:]=-1
  np.testing.assert_equal(metrics(z)[:,:,5:],0)
if __name__=='__main__':unittest.main()
