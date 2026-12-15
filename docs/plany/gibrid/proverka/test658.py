from core658 import *
import unittest
class K661(unittest.TestCase):
 def setUp(self):
  r=np.random.default_rng(413)
  self.f=np.exp(r.normal(size=(28,51,5)));self.X=features(self.f)
  self.y=self.f[:,:,1]*r.uniform(.1,2.,(28,51));self.y[1,2]=0
  self.v=np.datetime64('2015-01-01')+(np.arange(28)[:,None]+hh)
 def fit(self):
  return train(self.X,self.y,self.f[:,:,1],self.v)
 def test_gram(self):
  np.testing.assert_allclose(6/17+J/3+9*W/34+J*W/4,K,atol=1e-15)
  for s,a in BASE.items():
   np.testing.assert_allclose(a.sum(0),0,atol=1e-13)
   assert np.linalg.eigvalsh(a).min()>=-1.e-13
   if s!='S':np.testing.assert_allclose(a.reshape(3,17,51).sum(0),0,atol=1e-14)
   if s!='V':np.testing.assert_allclose(a.reshape(3,17,51).sum(1),0,atol=1e-14)
 def test_single(self):
  e=np.array([9.,2.,4.,3.,1.]);p=np.array([.1,.2,.4,.2,.1])
  v=np.datetime64('2015-01-01')+np.array([0,1,1,2,2])
  c,b=center(e,p,v)
  np.testing.assert_allclose(c,[0.,-4/3,2/3,2/3,-4/3])
  assert c[0]==0 and b[0][1]==1
 def test_empty(self):
  self.y[:,2]=np.nan
  fit=self.fit()
  assert fit['t']==0 and np.all(issue(self.f,fit)[0][:,:,5:]==self.f[:,:,1:2])
  assert train(self.X[:0],self.y[:0],self.f[:0,:,1],self.v[:0])['t']==0
 def test_gram_address(self):
  fit=self.fit()
  for m in ['SR','AE','AL','SL','VL','VR','AR','SE','VE']:
   s,k=m;x=map15(self.X,'R')
   for i in [3,16,50]:
    jj=(i%17+(m=='AL'))%17
    u=(ii==jj)-1/17;w=(hh==i//17)-1/3
    if s=='S':kernel=u*((hh==i//17) if k=='L' else 1)
    if s=='V':kernel=w*((ii==jj) if k=='L' else 1)
    if s=='A':kernel=u*w
    ref=(fit['p']*fit['ec' if k=='E' else 'e']*(x*x[5,i]).sum(2)*kernel).sum()
    self.assertAlmostEqual(ref,fit['proj'][m][5,i])
 def test_price(self):
  fit=self.fit();row=training(fit);pred,_=issue(self.f,fit)
  for s in BASE:
   m=s+'E'
   g=pred[:,:,RULES.index(m)];f=self.f[:,:,1]
   self.assertAlmostEqual(row['gain'+m],np.sum(fit['p']*(self.y/f-self.y/g+np.log(f/g))))
   assert abs(row['linear'+m]-fit['t']*row['norm2'+m])>1.e-12
 def test_prefix(self):
  q=train(self.X[:23],self.y[:23],self.f[:23,:,1],self.v[:23])
  f=issue(self.f,q)[0][:24];self.f[24:]*=77
  np.testing.assert_array_equal(f,issue(self.f,q)[0][:24]);np.testing.assert_array_equal(f,issue(self.f[:24],q)[0])
if __name__=='__main__':unittest.main()
