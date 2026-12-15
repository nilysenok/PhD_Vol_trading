from core741 import *
from core740 import derive,features
from core728 import prior
import unittest
class Test(unittest.TestCase):
 def setUp(self):
  r=np.random.default_rng(998)
  s=self.s=np.repeat(np.arange(44),4)
  i=self.i=np.tile(np.arange(4),44)+4*(s>=24)
  x=self.x=np.zeros((len(s),48))
  x[:,:6]=r.normal(size=(len(s),6))
  x[:,6:41]=r.normal(size=(44,35))[s]
  x[:,42:46]=r.normal(size=(44,4))[s]
  x[:,43]=-2*x[:,42]
 def test_rank(self):
  a,b,c,m=train(self.s,self.i,self.x,True)
  assert (a['c'],a['zero'],a['rcommon'],a['r'],a['zrank'])==(2,1,35,41,3)
  assert (c['dim'],c['q'],c['residual'],c['valid'])==(42,6,7,1)
  assert c['distance']<1.e-12
  y=self.x.copy()
  y[:,42:46]=y[:,6:10]
  a,b,c,m=train(self.s,self.i,y,True)
  assert not m[3].any() and not a['zrank']
 def test_sign(self):
  z=train(self.s,self.i,self.x)[3]
  for d in [0.,1.]:
   y=self.x.copy();y[:,43]+=d
   a,p=analyse(z,self.s,self.i,y,np.zeros(4))
   assert len(p)==6 and p[0]['sign']==-1 and p[0]['match'] and p[0]['diff']==int(d>0)
   assert p[1]['train']>1.e-5
 def test_threshold(self):
  assert rank(np.array([1.,1.e-10]),True)==(1,False)
  assert rank(np.array([1.,1.e-12]),True)==(1,True)
  assert rank(np.array([1.e-7]))==(1,False)
  assert rank(np.array([1.e-9]))==(0,False)
 def test_future(self):
  ds=np.arange('2014-10-01','2015-03-01',dtype='datetime64[D]')
  s=ds[-66:];r=np.random.default_rng(59)
  a=[(ds,r.uniform(size=len(ds))) for i in range(17)]
  J=r.uniform(size=(17,len(ds)))
  args=np.full(17,.003),np.full(17,.1),np.full(17,22)
  def make(ax,j,t):
   m=derive(ax,t,j)[0];z=prior(ax,t,*args)
   return features(m,z,z[0][:,:,0],1)
  x=make(a,J,s)
  for k in (0,-1,35):
   d=s[k]
   x0=make([(t[t<d],v[t<d]) for t,v in a],J[:,ds<d],s[[k]])
   x1=make([(t,np.where(t<d,v,10.)) for t,v in a],np.where(ds<d,J,10.),s[[k]])
   np.testing.assert_equal(x[[k]],x0)
   np.testing.assert_equal(x[[k]],x1)
if __name__=='__main__':unittest.main()
