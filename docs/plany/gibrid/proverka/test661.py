from test660 import Interpolate,Flow,Tetrad,Ordered,Marginals,Online,Tail,unittest
from core661 import *
class Opening(unittest.TestCase):
 def setUp(self):
  self.t=np.datetime64('2015-01-21T11:00')+np.arange(6)*np.timedelta64(10,'m')
  self.t[0]-=np.timedelta64(4,'D')
  self.c=np.array([1.,2.,4.,.25,2.,4.]);self.o=self.c.copy();self.o[1]=4.
 def test_identity(self):
  t,o,c=self.t,self.o,self.c
  x,g=build(t,o,c)
  os=o.copy();os[1]=.5
  y,_=build(t,os,c)
  np.testing.assert_allclose(x[[0,6,12]],y[[0,6,12]]*[1,-1,-1])
  z,_=build(t,1/o,1/c)
  np.testing.assert_allclose(x[[0,6,12]],z[[0,6,12]]*[1,1,-1])
  assert x[18]==1 and x[11]==1
 def test_ir(self):
  t,o,c=self.t,self.o,self.c
  for i in [0,1,2,3,4]:
   assert not build(t[:i],o[:i],c[:i])[0].any()
  assert not build(t[1:],o[1:],c[1:])[0].any()
  assert not build(t,o,c,True)[0].any()
  t[3:]+=np.timedelta64(1,'m')
  assert not build(t,o,c)[0].any()
 def test_zero(self):
  self.c[1]=1.
  z,g=build(self.t,self.o,self.c)
  assert z[11]==1 and z[13]==0 and z[8]==0 and g[6]==0
  self.o[1]=1.
  z,g=build(self.t,self.o,self.c)
  assert z[0]==z[6]==z[12]==0 and z[9]==0
 def test_future(self):
  t,o,c=self.t,self.o,self.c
  f,_=build(t,o,c)
  t=np.r_[t,t[1:]+np.timedelta64(1,'D')]
  o=np.r_[o,o[1:]*6];c=np.r_[c,c[1:]*3]
  j=t<np.datetime64('2015-01-22')
  np.testing.assert_array_equal(build(t[j],o[j],c[j])[0],f)
 def test_ortho(self):
  rng=np.random.default_rng(42)
  raw=rng.normal(size=(80,17,25));raw[:,:,18]=1
  raw[:,:,0]=2*raw[:,:,2]+np.arange(17)
  days=np.datetime64('2015-01-01')+np.arange(len(raw))
  axes=[(days,np.ones(80)) for i in range(17)]
  mem=[[pairs_for(axes,days,raw,j,5) for j in range(3)]]
  clean,inv,row=decompose(mem,raw)
  assert [z['rank'] for z in row]==[10,11,11]
  assert row[0]['after']<1.e-19
  assert abs(row[0]['beta1']-2)<1.e-14
  np.testing.assert_allclose(inv[:,:,0],np.tile(np.arange(17),(80,1)),atol=1.e-13)
  assert len(clean[0][1][0][0])==75
  raw[:]=0
  assert decompose([],raw)[2][2]['rank']==0
if __name__=='__main__':unittest.main()
