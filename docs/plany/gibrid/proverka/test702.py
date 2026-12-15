from core702 import *
from test701 import Synthetic,Trials,unittest,pd
class Checks(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(705)
  self.g=self.rng.normal(size=17);self.h=np.diag(self.rng.uniform(size=17))
 def test_uniform(self):
  c=np.linspace(.5,1.3,17)
  Z=normalize(E*np.outer(c,c))
  eq(Z,E)
  with self.assertRaises(AssertionError):orbit(self.g*0,self.h,Z)
  u=orbit(self.g,self.h,Z)[3]
  for x in u.values():
   with self.assertRaises(AssertionError):barrier(tangents(np.ones((18,17)),x))
 def test_deriv(self):
  r=self.rng.exponential(size=(40,17));r[0]=0
  l=tangents(self.rng.normal(size=r.shape),self.rng.normal(size=(17,17)))
  s,info=evaluate(l,r,np.ones(17))
  def f(x):return (-r[:,None,:]*np.expm1(-x*l)-x*l).mean((0,2))
  e=1.e-5
  eq((f(e)-f(-e))/(2*e),np.array([a['W'] for a in s]))
  np.testing.assert_allclose(-(f(e)+f(-e))/e**2,[a['H'] for a in s],atol=1.e-8)
  daily=((r[:,None,:]-1)*l).mean(2)
  eq(info['minimum'],min(np.delete(daily[:,0]-daily[:,1:].mean(1),j).mean() for j in range(len(r))))
  l[1:]=0
  assert evaluate(l,r,np.ones(17))[1]['minimum']<=1.e-10
 def test_all(self):
  for end in (2016,2018):
   d=pd.bdate_range('2014-01-01',f'{end}-12-31').to_numpy(dtype='datetime64[D]')
   arr=self.rng.lognormal(size=(17,len(d)))
   arr[0,11]=0
   arr[3,d==BAD]=np.nan
   raw=list(zip([d]*17,arr))
   s=d[d>=np.datetime64('2015-01-01')]
   f=self.rng.lognormal(size=(len(s),17,3))
   w=inputs(f,self.rng.lognormal(size=f.shape))
   for period in [*pd.period_range('2015Q1',f'{end-1}Q4',freq='Q'),pd.Period(end,freq='Y')]:
    start=np.datetime64(period.start_time,'D');finish=np.datetime64(period.end_time,'D')+1
    here=(s>=start)&(s<finish)
    ok,targets=target(s[here],[d]*17,finish)
    y=outcomes(raw,targets,f[here][ok])
    short=[(z[z<start],a[z<start]) for z,a in raw]
    changed=[(z,np.where(z<start,a,8.)) for z,a in raw]
    _,v,keep=support(s,[d]*17,start,w)
    if not keep.any():continue
    a=descriptors(short,start)
    assert a[2]==descriptors(changed,start)[2]
    base=networks(*a[:2])['AR']
    Z=normalize(base)
    values=outcomes(short,v[keep],f[:len(v)][keep])
    eq(values,outcomes(changed,v[keep],f[:len(v)][keep]))
    prev=w[:len(v)][keep]
    g,H0=fresh(values,prev,s[:len(v)][keep])
    center=prev[...,2].mean(0)
    for j in range(3):
     _,e,x,u,M=orbit(g[j],H0[j],Z)
     for U in u.values():
      barrier(tangents(prev[:,:,j,2]-center[:,j],U))
      q=tangents(w[here][ok,:,j,2]-center[:,j],U)
      score,info=evaluate(q,y[:,:,j],mnorm(U,M))
      assert len(score)==17
if __name__=='__main__':unittest.main()
