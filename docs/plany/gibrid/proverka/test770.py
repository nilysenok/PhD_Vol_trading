from core770 import *
import unittest
class Verify(unittest.TestCase):
 def test_donors(self):
  s=np.arange(3)
  v=np.ones((3,11),int)*2;v[0,-1]=1
  m=np.zeros_like(v,bool);m[0,:]=True
  y=np.ones_like(v)*4.;y[0,0]=10.;y[0,-1]=40.
  F=np.ones_like(y)*2;x=np.zeros((*v.shape,14),int);x[0,0,0]=1
  assert [(i,r,q) for i,(_,_,r,q) in contributions(s,v,m,y,F,x)]==[(0,5.,2.)]
  F[1:]=1.;y[1:]=4.
  assert next(contributions(s,v,m,y,F,x))[1][2:]==(5.,2.)
  self.assertRaises(AssertionError,list,contributions(s,v,m,y,F*0,x))
 def test_H(self):
  z=np.ones(14,dtype='i8')
  a,b,e=transfer(z,[(0,z,2.,4.),(1,z,4.,8.)])
  np.testing.assert_equal(a,3.)
  np.testing.assert_allclose(b,3/12+6*11/12)
  np.testing.assert_equal(e,-3.)
 def test_mirror(self):
  q=np.ones(14,dtype='i8');q[-1]=5000
  z=np.stack([q,q]);z[1,-1]*=-1
  a=weights(q,z)
  assert a[2,0]>a[2,1] and a[1,0]==.5 and a[3,0]==a[2,1]
 def test_limits(self):
  f=np.ones((2,3));f[:,0]=2.
  e=np.zeros((2,3,4));e[:,0]=99.
  a,b=redistribute(f,e,np.array([[1,1,1],[1,0,0]],bool))
  assert b[0].all() and a[0,0,1]==1.5 and (a[1]==1).all()
 def test_cut(self):
  x=np.ones((3,3,14),int);f=np.ones((3,3));g=[[],[],[]]
  assert (predict(g,3,x,f)[0]==1).all()
  g[0]=[(1,x[0,0],2.,1.),(2,x[1,0],3.,1.)]
  self.assertRaises(AssertionError,predict,g,2,x,f)
  y,act,_=predict(g,3,x,f)
  assert act[-1,0] and y[-1,0,0]==2.5
  x[-1]=0;f[-1]=10.
  np.testing.assert_equal(y[:2],predict(g,3,x[:2],f[:2])[0])
  np.testing.assert_equal(y[:2],predict(g,3,x,f)[0][:2])
  assert len(set(rules))==18
if __name__=='__main__':unittest.main()
