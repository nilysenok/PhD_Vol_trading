from core659 import *
import unittest
class K662(unittest.TestCase):
 def setUp(self):
  self.r=np.random.default_rng(413)
  self.f=np.exp(self.r.normal(size=(28,51,5)));self.X=features(self.f)
  self.y=self.f[:,:,1]*self.r.uniform(.1,2.,(28,51));self.y[1,2]=0
  self.v=np.datetime64('2015-01-01')+(np.arange(28)[:,None]+hh)
  self.sign=np.tile(np.sign(self.f[:,34:,1]-self.f[:,:17,1]),(1,3))
 def test_segment(self):
  a=np.array([1.,0.])
  for b,r in [(a,a),(-a,a*0),(a[::-1],np.ones(2)*.5),(2*a,a),(.3*a,.3*a)]:
   m,q=project(a,b)
   np.testing.assert_allclose(m,r,atol=1.e-14)
  assert project(a,a+1.e-15)[1]['tied']
 def test_sign(self):
  z=np.ones_like(self.sign)
  z[:,1]=0;z[:,2]=-1
  g=grid(self.X,self.v,self.y,np.ones_like(z),z)
  for n,o,(d,k,w),own in sample(g,'A',0):
   assert len(d)==n*14 and not np.isin(k,[0,1,2]).any()
  assert not len(sample(g,'A',1)[0][1])
 def test_alignment(self):
  p=np.ones_like(self.y);p[2,[17,34]]=0;p[3,17]=0
  g=grid(self.X,self.v,self.y,p,self.sign)
  for n,o,(d,k,w),(di,ki,wi) in sample(g,'V',0):
   assert (self.v[d,k]==self.v[di,ki][o.searchsorted(self.v[d,k])]).all()
   assert np.all(d!=self.v[d,k].astype(int)-self.v[0,0].astype(int))
   assert self.v[0,0] not in o and self.v[4,0] not in o
 def test_dup(self):
  self.v[1,0]=self.v[0,0]
  self.assertRaises(AssertionError,grid,self.X,self.v,self.y,np.ones_like(self.y),self.sign)
 def test_zeros(self):
  q=train(self.X,self.y,self.f[:,:,1],self.v,self.sign,True)
  assert q['n'][2]==28
  for s in BASE:
   i=16
   np.testing.assert_array_equal(q['G'][s+'U'][i],q['G'][s+'R'][0])
   x=map15(self.X,'R')
   assert np.max(abs(x[:,i]@q['G'][s+'U'][i]-x[:,0]@q['G'][s+'R'][0]))>1.e-12
  for r in q['params'][:51]:assert r['lamE']==.5
 def test_cold(self):
  q=train(self.X[:0],self.y[:0],self.f[:0,:,1],self.v[:0],self.sign[:0],True)
  assert np.all(issue(self.f,q)[0][:,:,5:]==self.f[:,:,1:2])
 def test_winners(self):
  for s in BASE:
   l=dict.fromkeys(RULES,1.)
   l[s+'R']=.5
   l[{'A':'V','V':'S','S':'A'}[s]+'R']=.1
   assert winner(l,s)
   for k in controls(s):
    ll=l.copy();ll[k]=.5+1e-10
    assert not winner(ll,s)
    ll[k]=.49
    assert not winner(ll,s)
 def test_prefix(self):
  q=train(self.X[:23],self.y[:23],self.f[:23,:,1],self.v[:23],self.sign[:23])
  f=issue(self.f,q)[0][:24];self.f[24:]*=77
  np.testing.assert_array_equal(f,issue(self.f,q)[0][:24]);np.testing.assert_array_equal(f,issue(self.f[:24],q)[0])
if __name__=='__main__':unittest.main()
