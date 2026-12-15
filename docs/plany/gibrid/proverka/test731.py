from core731 import *
from core728 import prior
import unittest
class T(unittest.TestCase):
 def setUp(self):
  ds=np.arange('2014-12-01','2015-03-01',dtype='datetime64[D]')
  self.s=ds[22:]
  self.ax=[]
  for i,t in enumerate(NAMES):
   y=1+np.cos(np.arange(len(ds))+i)
   y[25:27]=.35;y[28]=0.
   if t=='IRAO':y[ds==np.datetime64('2015-01-20')]=np.nan
   self.ax.append((ds,y))
  self.args=np.full(17,.003),np.full(17,.1),np.full(17,22)
 def test_path(self):
  ok,e,x,ab=replay(self.ax,self.s,*self.args)
  xp=prior(self.ax,self.s,*self.args)[0]
  assert not ok[:2].any() and ok[2].all() and ok[7].all()
  assert not ok[(self.s>=np.datetime64('2015-01-21'))&(self.s<=np.datetime64('2015-01-22')),3].any()
  for j,h in enumerate(H):
   np.testing.assert_allclose(ab[h][ok],np.log(xp[:,:,j][ok]),rtol=0.,atol=2.e-13)
   assert not x[h][~ok].any() and not x[h][5,:,[2,5]].any()
   assert np.max(abs(x[h][:,:,2]))>1.e-6
  for k in [0,11,-1]:
   cut=self.s[k]
   for ax in [[(d[d<cut],y[d<cut]) for d,y in self.ax],[(d,np.where(d>=cut,100.,y)) for d,y in self.ax]]:
    test=replay(ax,self.s[[k]],*self.args)
    for h in H:np.testing.assert_equal(test[2][h],x[h][[k]])
 def test_linear(self):
  z=transform(*np.array([5.,1.,4.,0.,4.,2.,2.]))
  assert z[2]==0 and z[5]!=0 and z[0]==z[3] and z[1]==0
  a,b,c,d,e,f,g=np.arange(7.)**2
  z=transform(a,b,c,d,e,f,g);t=transform(e,f,g,d,a,b,c)
  assert z[2]==-t[2] and z[8]==t[8]
 def test_limits(self):
  z=np.ones(70)
  assert root(z,z,z)==0 and root(z,0*z,z)==.5 and root(z,4*z,z)==-.5
  assert root(z[:0],z[:0],z[:0])==0
  t=root(z,z*1.1,z)
  assert abs(22*t+70*(1.1-1/(1+t)))<1.e-12
 def test_overlap(self):
  x=np.arange(-3,4)[:,None];y=np.arange(-2,3)[None,:]
  for a,b in zip(overlap(x,y),(x-y,x+y)):
   np.testing.assert_equal(a,(abs(x)+abs(y)-abs(b))*np.sign(y)/2)
if __name__=='__main__':unittest.main()
