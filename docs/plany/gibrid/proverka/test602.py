import unittest
from test592 import Check
from test601 import Repeat
from core602 import *
def seq(n):
 y=np.tile([.5,1.5],n//2+1)[:n]
 x=(np.arange(n)>7).astype(int)
 return y,np.ones(n),x
class Odds(unittest.TestCase):
 def test_integer(self):
  d=np.arange(22);y=np.ones(22)*10;j=y.copy()
  self.assertEqual(lookup(d,y,j)[21],(False,False))
  j[-1]+=1.e-10
  self.assertEqual(lookup(d,y,j)[21],(False,True))
  y[-1]+=1.e-8
  self.assertEqual(lookup(d,y,j)[21],(True,False))
  for val in (0,np.nan):
   y[0]=val;self.assertFalse(lookup(d,y,j))
  y[:]=1.e-16;self.assertFalse(lookup(d,y,j))
 def test_peers(self):
  db=[{1:(j<7,1),2:(j<8,0)} for j in range(17)]
  for i in [13,14]:del db[i][1]
  for i in [15,16]:del db[i][2]
  mask,x=combine(db,0,1,2)
  self.assertEqual(mask,8190);self.assertEqual(x,[[1,0,0],[0,1,1]])
  del db[1][1]
  self.assertEqual(combine(db,0,1,2),(8188,None))
  self.assertEqual(combine(db,1,1,2),(0,None))
 def test_table(self):
  self.assertFalse(stat(*seq(21))[5]);self.assertTrue(stat(*seq(22))[5])
  y,q,x=seq(22)
  self.assertFalse(stat(y,q,x*0)[5]);self.assertFalse(stat(y*0+1,q,x)[5])
  z=stat(y,q,(y>1).astype(int));self.assertTrue(z[5]);self.assertEqual(z[3][0,1],0)
 def test_solve(self):
  p=np.array([.5,.1,.9,.001]);v=np.array([.5,.9,.6,.999])
  for psi in (4.,.25,1.,1.e-5,1.e5):
   t=solve(p,v,psi)
   if psi==4.:self.assertAlmostEqual(t[0],1/3)
   np.testing.assert_allclose(t*(1-p-v+t),psi*(p-t)*(v-t),atol=1.e-11)
   if psi!=1.:self.assertTrue(((psi-1)*(t-p*v)>0).all())
 def test_identity(self):
  s=stat(*seq(22))
  f=np.ones(6);X=np.tile([0,1],(6,1));X[0]=-1
  o,m=action(f,f,X,s);self.assertEqual(s[2],1.)
  np.testing.assert_array_equal(o[:,:2],1.)
  out,m=action(f,np.array([1.,s[0],1.2,1.,1.,.9]),X,s)
  np.testing.assert_array_equal(m,[1,4,3,0,0,0])
 def test_transfer(self):
  rng=np.random.default_rng(42)
  y=rng.random((8,17));F=rng.random((8,17,26))+.05
  L=y[:,:,None]/F;L=L-np.log(L)-1
  for j,(_,u,v) in enumerate(decompose(y,F)):
   self.assertAlmostEqual((L[:,:,1]-L[:,:,6+j*8]-L[:,:,0]+L[:,:,2+j*8]).mean(),u+v)
 def test_flags(self):
  d=np.arange('2014-10-01','2014-12-01',dtype='datetime64[D]');y=np.arange(1.,1.+len(d))
  j=np.sqrt(y);dates=d[-10:-4]
  out=flags([(d,y)]*17,[j]*17,dates)
  cut=flags([(d[:-5],y[:-5])]*17,[j[:-5]]*17,dates)
  y[-5:]=0;j[-5:]=0
  changed=flags([(d,y)]*17,[j]*17,dates)
  for a,b,c in zip(out,cut,changed):
   np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a,c)
 def test_break(self):
  days=np.arange('2015-01-01','2015-03-01',dtype='datetime64[D]')
  y=np.ones((len(days),17));z=y.copy();z[19,3]=np.nan;z[20,4]=0
  X=np.ones((len(days),17,2,3),int)
  samples=labels([(days,a) for a in z.T],days,(None,np.repeat(y[:,:,None],3,axis=2),y,None),X,1)
  self.assertIn(days[19],samples[3][0]);self.assertNotIn(days[19],samples[3][1]);self.assertIn(0,samples[4][2])
if __name__=='__main__':unittest.main()
