from core725 import *
import unittest
class Test(unittest.TestCase):
 def test_triples(self):
  a=np.zeros((3,17));a[1,0]=2;a[2,:2]=3
  ok=confirm(a,a)
  self.assertEqual(list(ok.sum(1)),[0,120,210])
  d=measure(a)
  assert d[0]==0
  np.testing.assert_allclose(d[1],(2*120/680)*(1-120/680)/3)
  u=np.ones((3,34,2));v=np.zeros((3,17));m=np.zeros((3,34))
  r,z=actions(u,v,m)
  np.testing.assert_equal(r[:,10],0.);np.testing.assert_equal(r[:,:10],1.)
 def test_alignment(self):
  d=np.arange('2015-01-01','2015-04-01',dtype='datetime64[D]')
  for k in (3,4,5):
   cal=[np.delete(d,35) if j>=17-k else d for j in range(17)]
   good,idx,keys,masks=layout(cal,d)
   self.assertEqual(good[41,0],k<=4)
   assert not good[:39].any() and not good[39,3]
   assert not good[41,-1]
   if k==4:self.assertEqual(masks[0][34],(1<<13)-2)
 def test_future(self):
  rng=np.random.default_rng(515)
  for size in (90,133):
   d=np.datetime64('2015-01-01')+np.arange(size)
   cal=[np.delete(d,[57,88]) if i==0 else d for i in range(17)]
   y=[rng.exponential(size=len(t)) for t in cal]
   for v in y:v[::13]=0
   y[3][cal[3]==BAD]=np.nan
   xp=rng.uniform(.1,2,(size,17,3))
   xp[23,1]=1.e-12
   for v in y:v[24]=1.e-12
   normal=produce(cal,d,d,y,xp)
   assert normal[0][57,0] and not normal[0][88,0]
   assert normal[0][39,0]
   for j in [0,39,57,88,size-1]:
    b=d[j]
    clipped=produce([t[t<b] for t in cal],d[[j]],d[:j],[v[t<b] for t,v in zip(cal,y)],xp[:j])
    altered=produce(cal,d[[j]],d,[np.where((t>=b)&np.isfinite(v),55.,v) for t,v in zip(cal,y)],np.where(d[:,None,None]>=b,0.2,xp))
    for f,l,r in zip(normal,clipped,altered):
     np.testing.assert_allclose(f[[j]],l,atol=1.e-10,rtol=1.e-10)
     np.testing.assert_equal(l,r)
if __name__=='__main__':unittest.main()
