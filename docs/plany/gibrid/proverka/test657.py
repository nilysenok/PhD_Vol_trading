from core657 import *
import unittest
class K660(unittest.TestCase):
 def setUp(self):
  self.r=np.random.default_rng(31241)
  self.f=np.exp(self.r.normal(size=(28,51,5)))
  self.y=self.f[:,:,1]*self.r.uniform(.2,2,size=(28,51))
  self.X=features(self.f)
 def fit(self):
  return train(self.X,self.y,self.f[:,:,1])
 def test_gram(self):
  q=self.fit()
  for m in M:
   x=map15(self.X,m)
   for i in [0,5,16,30,50]:
    a=(i%17+(m=='L'))%17
    b=i//17
    wt=np.asarray([(1+int(i1==a)+int(h1==b)+int(i1==a and h1==b))/4*int(m!='H' or h1==b)*int(m!='I' or i1==a) for i1,h1 in zip(ii,hh)])
    dot=(x*x[5,i]).sum(2)
    self.assertAlmostEqual((q['p']*q['e']*dot*wt).sum(),q['proj'][m][5,i])
  raw=q['raw'].reshape(3,17,15)
  s=raw+raw.sum(0)+raw.sum(1,keepdims=True)+raw.sum((0,1))
  np.testing.assert_allclose(s/4,q['G']['R'].reshape(s.shape),atol=1.e-15)
  self.assertEqual(len(set(sha.tobytes() for sha in q['proj'].values())),10)
 def test_tied(self):
  f=np.ones_like(self.f);x=features(f);fit=train(x,f[:,:,1],f[:,:,1])
  assert not np.any(x[:,:,5:]) and (issue(f,fit)[0]==1).all()
 def test_bad(self):
  for a in [np.nan,0,-1,np.inf]:
   self.f[1,2,2]=a
   self.assertRaises(AssertionError,features,self.f)
 def test_cold(self):
  self.y[:,2]=np.nan
  fit=self.fit()
  assert fit['t']==0 and np.array_equal(issue(self.f,fit)[0][:,:,5],self.f[:,:,1])
  assert train(self.X[:21],self.y[:21],self.f[:21,:,1])['t']==0
  assert train(self.X[:0],self.y[:0],self.f[:0,:,1])['t']==0
 def test_weights(self):
  self.y[0,0]=0;self.y[1,1:]=np.nan
  fit=self.fit();p=fit['p']
  assert p[0,0]>0 and fit['e'][0,0]==-1
  np.testing.assert_allclose(p.reshape(28,3,17).sum((0,2)),1/3)
  self.assertAlmostEqual(p[1,0],1/84)
 def test_limit(self):
  self.y[1,3]=1e40
  fit=self.fit()
  assert np.max(abs(fit['proj']['R']*fit['t']))<.2
  d=np.asarray([-.2,.2,-1e-20,1e-20,0.])
  np.testing.assert_allclose(rho(d)[2:],d[2:]**2/2,atol=0.)
 def test_sign(self):
  q=self.fit();d=-q['t']*q['proj']['R']
  assert (q['p']*(q['e']*d+rho(d))).sum()<0 and (q['p']*(-q['e']*d+rho(d))).sum()>0
 def test_h(self):
  q=self.fit()
  self.y[:,17:]*=2
  z=self.fit()
  np.testing.assert_array_equal(q['G']['H'][:17],z['G']['H'][:17])
  assert not np.array_equal(q['G']['R'][:17],z['G']['R'][:17])
 def test_z(self):
  y=self.f.copy()
  y[:,34:]*=4
  np.testing.assert_array_equal(map15(features(y),'Z'),map15(self.X,'Z'))
  assert not np.array_equal(features(y),self.X)
 def test_cut(self):
  q=train(self.X[:23],self.y[:23],self.f[:23,:,1])
  f=issue(self.f,q)[0][:24];self.f[24:]*=77
  np.testing.assert_array_equal(f,issue(self.f,q)[0][:24]);np.testing.assert_array_equal(f,issue(self.f[:24],q)[0])
if __name__=='__main__':unittest.main()
