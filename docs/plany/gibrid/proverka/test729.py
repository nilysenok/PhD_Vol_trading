from core729 import *
import unittest
def close(x,y):np.testing.assert_allclose(x,y,atol=1.e-11,rtol=0.)
class Donors(unittest.TestCase):
 def test_schur(self):
  a=np.array([[0.,2.,.25,.25,2.,e]])
  b=np.array([[0.,-1.,-.25,-.125,0.,0.]])
  c=np.array([[0.,.5,.25,.25,2.,e]])
  close(loading(a,b,c)**2,[[0,0,0,.1875,e,e]])
  with self.assertRaises(AssertionError):loading(a,b-1.e-15,c)
 def test_omega(self):
  n=5
  d=np.tile(np.datetime64('2015-03-02'),(2,n));d[0,4]+=1
  ok=np.ones_like(d,bool);ok[0,3]=False
  R=np.array([[0.,1.,-4.,np.nan,.5],[1.,.1,.2,-.25,4.]])
  a=np.full((2,n),.4);c=2*a;b=-.5*a;V=a+2*b+c
  for p in (0.,.5,1.):
   cc=a+b+p*(b+c);cc[:,1]=0.
   def calc(o,mask,idx):
    inputs=tuple(u[:,idx] for u in (d,mask,a,b,c,V,cc))
    info=structure(*inputs,p,o)
    cost(info)
    z=joint(R[:,idx],cc[:,idx],mask[:,idx],p,info)
    alt=dense(R[:,idx],d[:,idx],cc[:,idx],mask[:,idx],p,info)
    close(z+np.where(mask[:,idx],cc[:,idx]*(np.nan_to_num(R[:,idx])-.5*cc[:,idx])/(V[:,idx]+e),0.)[:,:,None],alt)
    return z
   z=calc(1,ok,np.arange(n))
   close(z,calc(-1,ok,np.arange(n)))
   close(z[:,::-1],calc(1,ok,np.arange(n)[::-1]))
   assert z[0,1,0]!=0. and z[0,1,2]==0.
   close(z[0,3:],0.)
   off=ok.copy();off[:,1:]=False
   close(calc(1,off,np.arange(n)),0.)
   if p==0:close(z[:,:,1],z[:,:,2])
   if p==1:close(z[:,:,1],z[:,:,0])
 def test_calendar(self):
  rng=np.random.default_rng(128)
  ds=np.arange('2014-09-01','2015-03-01',dtype='datetime64[D]');days=ds[-35:]
  axes=[]
  for i,name in enumerate(NAMES):
   d=np.delete(ds,-9) if i==0 else ds
   y=rng.exponential(size=len(d));y[-5]=0.;y[-3]=np.nan
   axes.append((d,y))
  args=(np.full(17,.01),np.full(17,.16),np.full(17,22))
  z=prior(axes,days,*args)
  assert z[1][-9,0]==z[1][-8,0]
  for h in H:
   g=estimates(z,h,np.ones((len(days),17)))
   close(g[1][-8,0],g[0][-8,0])
   close(g[1][[-4,-2]],1.)
   for t in (0,-8,-1):
    cut=days[t]
    for ax in [[(d[d<cut],y[d<cut]) for d,y in axes],[(d,np.where(d>=cut,12.,y)) for d,y in axes]]:
     data=prior(ax,days[[t]],*args)
     alt=estimates(data,h,np.ones((1,17)))
     for i in [0,1,2]:np.testing.assert_equal(g[i][[t]],alt[i])
if __name__=='__main__':unittest.main()
