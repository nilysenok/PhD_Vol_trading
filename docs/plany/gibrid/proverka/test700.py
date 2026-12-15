from core700 import *
from test697 import Test as Past
import unittest
class Test(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(700)
  self.r=self.rng.exponential(size=(32,17));self.r[0]=0
  self.c=self.rng.random((32,17))<.5
  self.a=self.rng.uniform(.5,1.3,17);self.b=self.rng.uniform(.25,.5,17)
 def test_omit(self):
  p,_,_=stats(self.r,self.c,self.a,self.b)
  W=(self.c-self.b)*(self.r-self.a)
  vals=[np.delete(W,i,axis=0).mean(0) for i in range(len(W))]
  y=np.column_stack([vals,np.mean(vals,axis=1)])
  eq(y.min(0),p['lo']);eq(y.max(0),p['hi'])
 def test_deriv(self):
  p,_,_=stats(self.r,self.c,self.a,self.b)
  def f(x,b):
   return (x*(self.c-b)*self.r+np.log1p(-x*self.a*(self.c-b))).mean(0)
  e=1.e-5
  eq((f(e,self.b)-f(-e,self.b))/(2*e),p['W'][:17])
  np.testing.assert_allclose(-(f(e,self.b)+f(-e,self.b))/e**2,p['H'][:17],atol=1.e-8)
  eq(f(e,self.c.astype(float)),np.zeros(17))
 def test_degenerate(self):
  c=self.c.copy();c[:,0]=True;c[:,1]=False
  p,_,_=stats(self.r,c,self.a,self.b)
  assert (p['J'][:2]==0).all()
  r=np.tile([3.,2.],(17,1)).T
  p,d,_=stats(r,r==2,np.ones(17),np.full(17,.1))
  assert p['J'][-1]<0<p['W'][-1] and d['opposite']==17
 def test_events(self):
  xp=np.ones((18,17,3));t=xp*2
  for i in range(3):
   u=t.copy();u[:,0,i]=.5
   codes=events(u,xp)
   for j in range(3):
    assert (codes['A'][:,0,j]==(i==j)).all()
    assert (codes['S'][:,0,j]==(i!=j)).all()
    assert (codes['V'][:,1,j]==(i==j)).all()
 def test_full(self):
  for end in (2016,2018):
   d=np.arange('2015-01-01',f'{end+2}-01-01',dtype='datetime64[D]')
   f,t,r=np.exp(self.rng.normal(size=(3,len(d),17,3)))
   n=0;sums=np.zeros((17,3));hits={c:sums.copy() for c in 'SVA'}
   for y in range(2015,end+1):
    b=np.datetime64(f'{y+1}-01-01')
    cal=[d[d<b]]*17
    _,ix=quarters(cal,y)
    _,s,k,v=panel(cal,y)
    i=d.searchsorted(s[k])
    code=events(t[i],f[i])
    short=events(t[d<b][i],f[d<b][i])
    a=r.copy();a[d>=b]=0
    before=assess('test',y,n,sums,hits,ix,r[i],code)
    assert before==assess('test',y,n,sums,hits,ix,a[i],short)
    after=assess('test',y,n,sums,hits,ix,2*r[i],code)
    for x,z in zip(before[0],after[0]):
     assert x['a']==z['a'] and x['b']==z['b']
     if y==2015:assert x['a']==1 and x['b']==.5
    n+=len(i);sums+=r[i].sum(0)
    for c in hits:hits[c]+=code[c].sum(0)
if __name__=='__main__':unittest.main()
