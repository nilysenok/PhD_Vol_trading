from core595 import *
from test592 import Check
from test594 import Gamma
import unittest
from scipy.special import roots_genlaguerre,roots_hermitenorm

class Features(unittest.TestCase):
 def setUp(self):
  self.ts=np.datetime64('2015-03-01T10:00')+np.arange(12)*np.timedelta64(10,'m')
 def test_ties(self):
  for x,k in [(1,0),(3,2),(5,2),(7,4)]:
   self.assertEqual(move(4e9-x,4e9+x),k)
   self.assertEqual(move(4e9+x,4e9-x),-k)
 def test_timing(self):
  p=np.array([1.,2.,3.,1.,3.,1.])
  a=daily(self.ts[:6],p)
  self.assertEqual(a[:3],(5,2,1))
  self.assertEqual(a[3][1],((1,2),(1,2)))
  b=daily(self.ts[:6],p[::-1])
  self.assertNotEqual(a[3][2][0],b[3][2][0])
  self.assertEqual(a[3][2][1],(315,5))
 def test_gap(self):
  r=daily(self.ts[[0,1,3,4]],np.array([1.,2.,3.,4.]))
  self.assertEqual(r[:3],(2,0,2))
  self.assertEqual(r[3][0][0][1],0)
  t=daily(self.ts,np.ones(12))
  self.assertTrue((signal([t]*6)<0).all())
  self.assertEqual(signal([r]*6).tolist(),[[-1,-1],[-1,-1],[0,0]])
 def test_control_only_unavailable(self):
  row=daily(self.ts[:5],np.array([1.,1.,1.,2.,3.]))
  self.assertEqual(signal([row]*6).tolist(),[[0,0],[-1,-1],[0,0]])
 def test_median(self):
  row=daily(self.ts,np.arange(1,13))
  self.assertTrue((signal([row]*6)==0).all())
  r=list(row);r[3]=[[(10**22+1,10**22)]*2]*3
  t=list(row);t[3]=[[(1,1)]*2]*3
  self.assertTrue((signal([t]*5+[r])==1).all())
 def test_causality(self):
  t=np.concatenate([self.ts+np.timedelta64(i,'D') for i in range(10)])
  p=np.arange(1,len(t)+1,dtype=float);p2=p.copy();p2[-12:]=10
  d,rows,x=features(t,p,'AA')
  np.testing.assert_array_equal(features(t,p2,'AA')[2],x)
  np.testing.assert_array_equal(signal(features(t[:-12],p[:-12],'AA')[1][-6:]),x[-1])
  t=t+(BAD-d[3])
  self.assertTrue((features(t,p,'IRAO')[2]<0).all())
 def test_permutation(self):
  p=np.array([1.,2.,4.,2.,1.]);a=daily(self.ts[:5],p)
  b=daily(self.ts[:5],np.array([1.,2.,1.,2.,1.]))
  self.assertEqual(a[3][1],((0,2),(2,2)))
  self.assertEqual(b[3][1],((2,2),(0,2)))
  self.assertEqual(a[3][0],b[3][0])
class Priors(unittest.TestCase):
 def test_support(self):
  for n in (21,22):
   x=np.zeros((n*2,3,2),np.int8);x[:n]=1
   history=[(0,j,j,0.,0.,1.,1.,j+.1,j-.9) for j in range(len(x))]
   K,Z=estimate(history,[x],2*n);rev,_=estimate(history,[1-x],2*n)
   self.assertEqual((K==1).all(),n==21)
   np.testing.assert_array_equal(K,rev[:,:,[1,0,3,2,4]])
   self.assertEqual(Z[4]['n'],2*n)
 def test_floor(self):
  a=summarize(np.zeros(100),np.zeros(100),22)
  self.assertEqual(a['k'],22.)
  self.assertTrue(a['bound'])
 def test_moment(self):
  for alpha in (1.,.25,22.):
   x,w=roots_genlaguerre(5,alpha-1);z,u=roots_hermitenorm(36)
   y=(x[:,None]/alpha)*np.exp(.5*z)
   m=(np.exp(-.25)*(y/np.exp(.125))**2-1)
   self.assertAlmostEqual(np.sum(m*w[:,None]*u)/w.sum()/u.sum(),1/alpha,places=11)
 def test_prior(self):
  d=np.arange('2014-06-01','2014-12-01',dtype='datetime64[D]');y=np.exp(np.sin(np.arange(len(d)))-8.)
  a=[(d,y.copy()),(d[::2],y[::2])]
  c=d[121];r=historical(a,c,c+2)[0]
  a[0][1][121:]=0
  b=historical(a,c,c+2)[0]
  self.assertEqual(r[:6],b[:6]);self.assertEqual(b[-1],-1.)
 def test_carry(self):
  d=np.arange('2014-06-01','2014-12-01',dtype='datetime64[D]');y=np.exp(np.sin(np.arange(len(d)))-8.)
  a=[(d,y.copy()),(d[::2],y[::2])]
  c=d[121];dates=d[121:125]
  x=[np.full((len(u),3,2),-1,np.int8) for u,_ in a];x[0][121]=0
  coef=np.ones((2,3,5));coef[0]=4.
  F,t,s,n=replay(a,x,c,dates,coef,True)
  self.assertEqual(n[0,1],1)
  self.assertNotEqual(F[22][2,0,1],F[22][2,0,2])
  for j,key in enumerate(dates):
   cut=[(u[u<key],z[u<key]) for u,z in a]
   rep=[(u,np.where(u>=key,9999,z)) for u,z in a]
   for A in [cut,rep]:
    other=replay(A,x,c,dates[:j+1],coef,False)[0]
    for h in H:np.testing.assert_array_equal(F[h][:j+1],other[h])
  F=replay(a,x,c,dates,np.ones_like(coef),True)[0]
  for h in H:
   for j in range(2,11):np.testing.assert_array_equal(F[h][:,:,1],F[h][:,:,j])
if __name__=='__main__':unittest.main()
