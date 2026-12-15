from core755 import *
from datetime import date
import unittest
def d(a):return (date.fromisoformat(a)-epoch).days
class Check(unittest.TestCase):
 def test_holiday(self):
  h=d('2021-12-31')
  for k in (0,-7,7):
   v=[d(t)+k for t in ['2021-12-30','2021-12-31','2022-01-03']]
   np.testing.assert_equal(tag(v,k),[[v[i],h,i+1] for i in range(3)])
  self.assertRaises(AssertionError,layout,[date(2020,1,1)]*2)
  self.assertRaises(AssertionError,layout,[date(2020,1,6),date(2020,1,8)])
 def test_episode(self):
  v=list(map(d,['2018-07-03','2018-07-04','2018-07-05','2018-07-06']))
  t=tag(v*17,0)
  assert len(t)==4 and counts(t,'T')==dict(bg=1,plus=1,ph=1,minus=1,mh=1)
  assert counts(t,'L')['plus']==3 and counts(t,'C')['plus']==2
  for k in forms:assert not enough(counts(t,k),k)
  t=tag(v+list(map(d,['2018-09-04','2018-08-31','2018-09-03'])),0)
  for k in forms:assert enough(counts(t,k),k)
 def test_boundary(self):
  cut=d('2016-01-01');s=cut+np.arange(23);x=np.arange(cut-44,cut+24)
  cal=[x,np.delete(x,51)]
  a=split(cal,s,22,cut)
  assert a[:3]==(22,0,1) and a[3][-1]==cut-1 and a[4].tolist()==[s[-1]]
  assert split(cal,s,1,cut)[2]==43
  assert split([x,x],s,22,cut)[1]==1
  for alt in [[q[q<=s[-1]] for q in cal],[np.r_[q[q<=s[-1]],s+44] for q in cal]]:
   assert list(summary(alt,s,22,cut,1))==list(summary(cal,s,22,cut,1))
  assert np.array_equal(a[3],split([q[q<cut] for q in cal],s,22,cut)[3])
 def test_no_xp(self):
  cut=d('2016-01-01');s=cut+np.arange(365)
  x=[np.arange(cut-365,cut+365)]*17
  assert all(r['ready'] and not r['joint'] for r in summary(x,s,22,cut,0))
if __name__=='__main__':unittest.main()
