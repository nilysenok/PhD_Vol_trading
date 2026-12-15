from test787 import Test
from pre788 import *
import unittest
class Extra(unittest.TestCase):
 def test_donors(self):
  x=np.zeros((7,17,27),int);Y=np.ones((7,17));B=np.ones((1,17))
  x[:3,:10,0]=1;x[:3,:,24]=np.arange(17)*U
  t=np.array([3]);mask,z=make(x,Y,t,B)
  assert mask.sum()==9 and not mask[0,0] and mask[0,2]
  assert z[0,2,46]==2 and z[0,2,47]==1 and abs(z[0,2,51]-43/9)<1.e-14
  assert z[0,2,0]==.5 and z[0,2,42]==9/16
  x[3:]=0;Y[3:]=np.nan
  for a,b in zip(make(x[:3],Y[:3],t,B),(mask,z)):np.testing.assert_equal(a,b)
  x[3:]=22;Y[3:]=88
  for a,b in zip(make(x,Y,t,B),(mask,z)):np.testing.assert_equal(a,b)
  x[0,2,0]=0
  l,r=make(x,Y,t,B)
  assert l.sum()==1 and l[0,2] and not r[0,3].any()
  x[2,16,0]=1;x[0,2,0]=1
  assert make(x,Y,t,B)[0][0,0]
  assert not make(x,Y,np.array([2]),B)[0].any()
 def test_controls(self):
  rng=np.random.default_rng(108)
  z=rng.normal(size=(80,67));w=rng.random(80)
  z[:,1]=0;z[:,46]=z[:,47];z[:,48]=0
  a=stats(z,w)
  assert not a[2][:,2].any() and not a[-1][:,2].any()
  np.testing.assert_allclose(a[-1][:,0],a[-1][:,1],atol=1.e-11)
  z[:,46]*=5;z[:,2]*=9
  np.testing.assert_allclose(a[-1],stats(z,w)[-1],atol=1.e-11)
  x=np.ones((80,2));x[:,1]*=-1
  np.testing.assert_equal(root(x,1,1,0),0.)
  np.testing.assert_equal(root(x,1,100,0),[-1/12,1/12])
 def test_lag(self):
  d=pd.date_range('2015-03-19',periods=15)
  raw=pd.DataFrame(dict(date=np.repeat(d,17),ticker=np.tile(NAMES,len(d)),rv=1.))
  s=d[:11].to_numpy(dtype='datetime64[D]')
  y,v,m=label(raw,s,5)
  assert m[:6].all() and not m[6:].any()
  m[1,2]=False;s0,i,w=training(s,m)
  assert abs(w.sum()-6)<1.e-12
if __name__=='__main__':unittest.main()
