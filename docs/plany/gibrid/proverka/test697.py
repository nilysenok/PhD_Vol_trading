from core697 import *
import unittest
def profile(r,z,b,mode):
 x=z*b;y=r-x
 if mode=='D':e=y-1
 if mode=='S':e=y-y.mean(0)
 if mode=='V':
  e=y-y.mean(0);e-=e.mean(1,keepdims=True)
 if mode in 'DSV':return (e**2).sum()/len(e)/2
 f=np.exp(x)
 for _ in range(100):
  f*=r.sum(0)/f.sum(0)
  if mode=='A':f*=r.sum(1,keepdims=True)/f.sum(1,keepdims=True)
  if np.max(abs(f.sum(0)-r.sum(0)))<1.e-13:break
 eq(f.sum(0),r.sum(0))
 if mode=='A':eq(f.sum(1),r.sum(1))
 return (f-r*np.log(f)).sum()/len(r)
class Test(unittest.TestCase):
 def setUp(self):
  rng=np.random.default_rng(697)
  self.r=rng.uniform(.25,4,(15,17))
  x=rng.normal(size=self.r.shape)
  self.z=x-x.mean(1,keepdims=True)
 def test_profile(self):
  _,_,g,_=margin(self.r,self.z)
  for j,mode in enumerate('DSVAQ'):
   for i,axis in enumerate(np.r_[np.eye(17),np.ones((1,17))]):
    def f(t):return profile(self.r,self.z,t*axis,mode)
    est=(f(-1e-5)-f(1e-5))/2e-5
    self.assertAlmostEqual(est,g[1 if mode=='Q' else j,i]*(17 if i==17 else 1),7)
 def test_zero(self):
  r=self.r;r[:2]=0;r[:,1]=0
  _,_,g,_=margin(r,self.z)
  eq(g[3,1],0)
  eq(margin(r*0,self.z)[2][1:],0)
 def test_shift(self):
  _,_,g,b=margin(self.r,self.z)
  _,_,g1,_=margin(self.r+np.arange(17),self.z)
  eq(g[1:3],g1[1:3])
  assert abs(g[3,-1]-g1[3,-1])>1.e-6
 def test_interval(self):
  x=np.ones((4,4,18));x[:,1,0]=-1;x[:,2,1]=0;x[3,3,2]=-1;x[:,3,3]=eps
  _,_,a,s=interval(x)
  assert s['Srev']==1 and s['Vlost']==1 and s['Anew']==1 and not a[3,2] and not a[3,3]
 def test_bad(self):
  d=np.arange('2015-01-01','2016-01-01',dtype='datetime64[D]')
  with self.assertRaises(AssertionError):quarters([d]*16+[np.delete(d,66)],2015)
  with self.assertRaises(AssertionError):quarters([d[:-89]]*17,2015)
 def test_whole(self):
  for end in (2016,2018):
   rng=np.random.default_rng(697)
   d=np.arange('2015-01-01',f'{end+2}-01-01',dtype='datetime64[D]')
   f,t,r=np.exp(rng.normal(size=(3,len(d),17,3)))
   for j in range(3):
    annual=[]
    for y in range(2015,end+1):
     b=np.datetime64(f'{y+1}-01-01')
     keep=d<b
     rows,ix=quarters([d]*17,y)
     mask=panel([d]*17,y)[2]
     if y==2015:assert not mask[18]
     def calc(d,f,t,r):
      _,q=quarters([d]*17,y)
      np.testing.assert_equal(ix,q)
      i=np.flatnonzero((d>=np.datetime64(f'{y}-01-01'))&(d<b))[mask]
      _,z=state(f[i],t[i])
      return np.stack([margin(r[i[q==k],:,j],z[q==k,:,j])[2] for k in range(4)])
     result=calc(d,f,t,r)
     np.testing.assert_equal(result,calc(d[keep],f[keep],t[keep],r[keep]))
     a=r.copy();a[~keep]=42
     np.testing.assert_equal(result,calc(d,f,t,a))
     annual.append(result)
     val=interval(np.concatenate(annual))[2]
     if y>2015:assert ((val==0)|(np.sign(val)==np.sign(prior))).all()
     prior=val
if __name__=='__main__':unittest.main()
