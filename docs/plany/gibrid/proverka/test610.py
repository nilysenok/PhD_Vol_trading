from core610 import *
import unittest,hashlib
from types import SimpleNamespace
class Ordered(unittest.TestCase):
 def setUp(self):
  self.d=np.arange('2014-06-01','2015-05-01',dtype='datetime64[D]')
  self.c=np.datetime64('2014-10-01')
  self.ax=[(self.d,np.exp(-7+.35*np.sin((i+1)*np.arange(len(self.d))/6))) for i in range(17)]
 def test_pairs(self):
  x=np.arange(22.)-10.5;y=np.cos(x);y-=y.mean()
  self.assertAlmostEqual(A(x,x),np.var(x,ddof=1)-.5)
  self.assertAlmostEqual(A(x+y,x+y)-A(y,y)-A(x,x),2*A(x,y))
  self.assertAlmostEqual(step.sum(),0.);self.assertAlmostEqual((step*x).sum(),0.)
  self.assertAlmostEqual(np.linalg.norm(step),1.)
  e=np.broadcast_to(x[:,None],(22,17))
  b=build(e);b2=build(e+10)
  np.testing.assert_allclose(b[:,4:],b2[:,4:],atol=1.e-13)
  self.assertTrue((b[:,11:]==0).all())
  self.assertTrue((build(np.ones((22,17)))[:,4:]==0).all())
  self.assertTrue((b[:,8]==-.5).all())
 def test_grid(self):
  c=self.c;d=self.d;z=d[d>=c][:60]
  k=d.searchsorted(c)+28
  self.ax[0][1][k]=0;self.ax[3][1][k+1]=np.nan
  self.ax[2]=(np.delete(d,k+2),np.delete(self.ax[2][1],k+2))
  p=signals(self.ax,c,z)
  X,b,m,t=sequence(self.ax,z,p,1,[],1)
  self.assertEqual((b[22][0],b[23][0]),(21,22))
  self.assertTrue((X[:23]==0).all())
  self.assertEqual(b[31][2],str(z[27]))
  self.assertTrue(any(row[3]==0 for row in t))
  for j in (0,22,23,30,-1):
   cut=z[j];q=z[z<=cut]
   for A0 in [[(d[d<cut],y[d<cut]) for d,y in self.ax],[(d,np.where(d>=cut,999.,y)) for d,y in self.ax]]:
    pp=signals(A0,c,q)
    X0=sequence(A0,q,pp,1,[],1)[0]
    np.testing.assert_array_equal(X0[-1],X[j])
    np.testing.assert_array_equal(pp[1][-1],p[1][j])
 def test_scenario(self):
  d=self.d
  for h in H:
   mem=[];prior=[]
   for start,end in [('2014-10-01','2015-01-01'),('2015-01-01','2015-04-01'),('2015-04-01','2015-05-01')]:
    c=np.datetime64(start);dt=d[(d>=c)&(d<np.datetime64(end))]
    pack=signals(self.ax,c,dt)
    X,b,mem,t=sequence(self.ax,dt,pack,h,mem,start)
    coeff=train(prior,c,{},[])
    f=forecast(X,pack[1][:,:,H.index(h)],pack[2],coeff)
    if not prior:self.assertTrue((f[:,:,1,None]==f[:,:,2:]).all())
    else:self.assertTrue((f[:,:,1,None]!=f[:,:,2:]).any())
    prior.extend(t)
 def test_decode(self):
  data=np.arange(34,dtype='<f8').tobytes()
  ref=[SimpleNamespace(days=2,sha256=hashlib.sha256(data).hexdigest())]
  self.assertEqual(len(data),decode(data,ref))
  for x in (b'',data[:-1],data[::-1],data+b'x'):
   with self.assertRaises(AssertionError):decode(x,ref)
 def test_ir(self):
  import pandas as pd
  x=axis(pd.DataFrame({'ticker':NAMES,'date':pd.Timestamp('2015-01-20'),'rv':1.}))
  self.assertTrue(np.isnan(x[3][1][0]))
if __name__=='__main__':unittest.main()
