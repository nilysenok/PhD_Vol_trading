from core696 import *
import unittest
class Test(unittest.TestCase):
 def test_calendar(self):
  axis=np.arange('2015-01-01','2016-05-01',dtype='datetime64[D]')
  cal=[axis]*16+[np.delete(axis,107)]
  a=panel(cal,2015)
  self.assertGreater(a[0]['split'],0)
  self.assertTrue((a[3][:,3,:]!=BAD).all())
  self.assertTrue((a[3][:,:,2]>np.datetime64('2015-04-01')).any())
  for mode in ('cut','replace'):
   seq=[d[d<np.datetime64('2016-01-01')] for d in cal]
   if mode=='replace':seq=[np.r_[d,np.datetime64('2016-05-02')] for d in seq]
   b=panel(seq,2015)
   for x,y in zip(a,b):np.testing.assert_equal(x,y)
  with self.assertRaises(AssertionError):panel([axis[:30]]*17,2015)
  with self.assertRaises(AssertionError):panel([np.r_[axis,axis[19]]]*17,2015)
 def test_rounded(self):
  p=np.ones((5,17,3));p[0,:,2]-=.49e-12;p[1,:,2]-=.51e-12
  q,z=state(p,p)
  assert q.sum()==17 and q[1].all() and not z.any()
 def test_profile(self):
  r=np.array([0.,2,1,6]);z=np.array([1.,-.1,.5,-1])
  def f(b):return np.log(np.mean(r*np.exp(-b*z)))+b*z.mean()
  self.assertAlmostEqual(prof(r,z),(f(-1e-5)-f(1e-5))/2e-5,9)
  self.assertAlmostEqual(prof(r,z),prof(77*r,z),14)
  self.assertIsNone(prof(r*0,z))
  self.assertEqual(sign(eps),0);self.assertEqual(sign(-eps),0)
  self.assertEqual(prof(r*0+1,z),0)
  with self.assertRaises(AssertionError):profile(r,z,r>0,np.array([1,1,2,3]))
 def test_cells(self):
  r=np.array([0.,1.,3.,1]);z=np.array([.1,.2,.3,.4]);days=np.arange(4)
  a=annual([profile(r,z,r==0,days)])
  b=annual([profile(2*r,z,r<0,days+4)])
  rows,summary=compare(a,b)
  assert rows[0]['common']==1 and rows[0]['N']!=0 and summary['partial']==1
  c=annual([profile(r*0,z,r>0,days+4)])
  rows,summary=compare(a,c)
  assert rows[0]['reaction'] is None and summary['missing']==1
 def test_shock(self):
  r=np.array([1.,1.,2.]);z=np.array([0.,0.,1.]);c=r>1
  a=annual([profile(r,z,c,np.arange(3)+10*i) for i in range(17)])
  for spreadout in (True,False):
   b=annual([profile(r,-z,c,np.arange(3)+200+10*i*spreadout) for i in range(17)])
   rows,summary=compare(a,b)
   assert summary['flip_l']==17 and summary['robust']==0 and summary['A']==(1 if spreadout else 17)
  b=annual([profile(r-1,-z,c,np.arange(3)+200) for i in range(17)])
  assert compare(a,b)[1]['excluded']==1
 def test_full(self):
  rng=np.random.default_rng(696);prior=None
  for year in range(2015,2019):
   seq=np.arange(str(year)+'-01-01',str(year)+'-06-01',dtype='datetime64[D]')
   info,s,k,v=panel([seq]*17,year)
   xp,t=np.exp(rng.normal(size=(2,*v.shape)))
   c,z=state(xp,t);r=rng.exponential(size=v.shape)
   current=[annual([profile(r[:,i,j],z[:,i,j],c[:,i],v[:,i,j]) for i in range(17)]) for j in range(3)]
   if prior:
    for old,new in zip(prior,current):assert len(compare(old,new)[0])==17
   prior=current
if __name__=='__main__':unittest.main()
