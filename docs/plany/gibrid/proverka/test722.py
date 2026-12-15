from pre722 import *
from test721 import Influence
import unittest
class Curve(unittest.TestCase):
 def test_axis(self):
  for i,c in axes.items():
   for j,d in axes.items():
    if i!=j:self.assertAlmostEqual(sum(c*d),0)
  self.assertAlmostEqual(sum(axes['V']*H),0)
  self.assertEqual(len(set(RULES)),23)
 def test_analytic(self):
  rng=np.random.default_rng(16);x=rng.uniform(-1,1,(23,17));mask=rng.uniform(size=x.shape)>.2
  mask[:,2]=False
  for c in axes.values():
   r=rng.uniform(0,4,(23,17,3))
   T,G,P,I,w,der=fit(x,mask,r,c)
   def score(t,i=None):
    vals=[]
    for j in range(len(x)):
     use=np.flatnonzero(mask[j]) if i is None else ([i] if mask[j,i] else [])
     if len(use):
      a=x[j,use,None]*c
      vals.append(np.mean(a*(r[j,use,:]-1/(1+t*a))))
    return fsum(vals)+22*t
   for i,p in enumerate(P):self.assertAlmostEqual(der[i],score(p,i),places=11)
   self.assertAlmostEqual(der[-1],score(G),places=11)
   assert I[2]==0 and T[2]==G and P[2]==0
  r=np.broadcast_to(1+np.array(H)*.125,(*x.shape,3))
  check(fit(x,mask,r,axes['V'])[0],0.)
  for R,exp in [(100,-.5),(0,.5)]:
   t=fit(np.ones_like(x),np.ones_like(mask),np.full(r.shape,R),axes['Z'])
   check(t[0],exp)
 def test_calendar(self):
  s=np.arange('2015-01-01','2015-03-01',dtype='datetime64[D]');cut=s[-1]
  cal=[s]*17;cal[0]=np.delete(s,8)
  v=calendar(s,cal,cut);ir=NAMES.index('IRAO')
  assert np.isnat(v[8,0]).all() and v[7,0,0]==s[9] and np.isnat(v[s.searchsorted(BAD)-1,ir,0])
  assert np.isnat(v[-1]).all() and not np.isnat(v[-2,:,0]).any() and np.isnat(v[-2,:,2]).all()
 def test_full_path(self):
  rng=np.random.default_rng(8)
  for year in (2016,2018):
   s=np.arange('2015-01-01',f'{year+1}-01-01',4,dtype='datetime64[D]')
   past=np.empty((0,17,len(cols)));rows=[]
   for b in periods(year):
    cut=np.datetime64(b.start_time,'D');last=np.datetime64(b.end_time,'D')
    now=s[(s>=cut)&(s<=last)];n=len(now)
    F=rng.uniform(.25,1.25,(n,17,3))
    z=shape(F,rng.uniform(0,2,(n,17,2)))[1]
    v=calendar(s,[s]*17,cut)
    log,ok=support({},v,past,z);rows+=log
    mask=~np.isnat(v).any(2)
    raw=rng.uniform(0,5,v.shape)
    model=estimate(mask,raw,past,ok,{},[])
    raw[~mask]=1.e9
    alt=estimate(mask,raw,past,ok,{},[])
    parent={h:rng.uniform(.1,2.,(n,17,6)) for h in H}
    out=prices(parent,z,model)
    for h in H:
     np.testing.assert_equal(prices(parent,z,alt)[h],out[h])
     assert out[h].shape==(n,17,23)
     if not len(past):np.testing.assert_equal(out[h][:,:,5:],np.repeat(parent[h][:,:,[1]],18,axis=2))
    past=np.concatenate((past,z))
   assert model and len(model)==18
if __name__=='__main__':unittest.main()
