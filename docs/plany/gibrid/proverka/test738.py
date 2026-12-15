from core738 import *
from core728 import prior
import unittest
class End(unittest.TestCase):
 def setUp(self):
  self.ds=ds=np.arange('2014-10-01','2015-03-01',dtype='datetime64[D]')
  self.s=ds[-66:]
  rg=np.random.default_rng(77)
  self.axis=[]
  self.beta=rg.normal(size=17)
  for i,t in enumerate(NAMES):
   y=rg.uniform(size=len(ds));y[-5]=0.
   if i==3:y[ds==np.datetime64('2015-01-20')]=np.nan
   self.axis.append((ds,y))
  self.args=np.full(17,.003),np.full(17,.1),np.full(17,22)
 def test_derive(self):
  s=self.s;ds=self.ds
  z=prior(self.axis,s,*self.args)
  m,c=derive(self.axis,s,self.beta)
  k=s.searchsorted(np.datetime64('2015-01-20'))
  assert m[0][k].all() and not m[0][k+1:k+25,3].any() and m[0][k+25,3]
  assert m[0][-4].all() and m[3][-4].sum()==0
  for j,h in enumerate(H):
   x=features(m,z,z[0][:,:,j],h)
   y,v,ok=target(self.axis,s,m[0],h)
   assert not ok[-h:].any()
   idx,i=np.nonzero(ok)
   mem=[(s[idx],i,v[ok],y[ok]/z[0][:,:,j][ok],x[ok])]
   sol=projection(mem)
   assert set(a['rank'] for a in sol[-1])=={0,11}
   g=issue(x,z[0][:,:,j],m[0],sol)[0]
   assert (g>0).all()
   for k in (0,-1,25):
    cut=s[k]
    for ax in [[(d[d<cut],r[d<cut]) for d,r in self.axis],[(d,np.where(d<cut,r,100.)) for d,r in self.axis]]:
     mm,_=derive(ax,s[[k]],self.beta)
     zz=prior(ax,s[[k]],*self.args)
     xx=features(mm,zz,zz[0][:,:,j],h)
     np.testing.assert_equal(xx,x[[k]])
     np.testing.assert_equal(issue(xx,zz[0][:,:,j],mm[0],sol)[0],g[[k]])
 def test_rank(self):
  x=np.ones((40,17));s=self.s[:40]
  model=projection([(s,np.zeros(40,int),s+1,np.ones(40),x)])
  assert not any(t['identified'] or t['rank'] for t in model[-1])
 def test_coord(self):
  a=np.arange(13)-5
  for f in [a,-a,a+2]:
   p=panel(a,f,self.beta[:13])
   np.testing.assert_allclose(p[:,11:].sum(0),0.,atol=1.e-14)
   np.testing.assert_allclose(p[:,10],panel(a,np.roll(f,1),self.beta[:13])[:,9])
   np.testing.assert_allclose(p[:,12],np.roll(p[:,11],1))
 def test_gap(self):
  ds=self.ds;sel=ds!=ds[-2]
  for i in range(9):
   self.axis[i]=(ds[sel],self.axis[i][1][sel])
   m,c=derive(self.axis,ds[[-1]],self.beta)
   assert int(c[0])==((2**17-2**(i+1)) if i<8 else 0)
if __name__=='__main__':unittest.main()
