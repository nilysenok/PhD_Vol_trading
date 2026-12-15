from core744 import *
from itertools import product
import unittest
def day(x):return int(np.datetime64(x,'D').astype(int))
class T(unittest.TestCase):
 def test_events(self):
  ds=day('2016-01-01')+np.arange(12)
  assert fest(ds).sum()==8 and weekday(ds[0])==4
  assert [int(t) for t in marker(ds[0]-5,ds[0])]==[1,1,1]
  assert fest(np.array(list(map(day,('2016-02-23','2016-03-08','2016-05-01','2016-05-09','2016-06-12','2016-11-04'))))).all()
  assert Apath(ds[:1],ds[:1]-1,1)[0].tolist()==[1,2,2]
 def test_tree(self):
  s=day('2016-01-29')+np.arange(4);d=s-np.arange(1,5)
  p=np.array([[0,1,.25,.5,.5],[1.,.2,.3,.4,.7],[1.]*5,[0.]*5])
  H=(1,2,3,5);A={h:np.eye(4)[Apath(s,d,h)] for h in H}
  res=forecast(s,d,p,A,H)
  for h,(prob,tail) in res.items():
   for i in range(len(s)):
    cur=np.zeros((3,4));miss=0.
    for arr in product([0,1],repeat=p.shape[1]):
     mass=np.prod(np.where(arr,p[i],1.-p[i]))
     if sum(arr)<h:
      cur+=mass*A[h][i];miss+=mass
     else:
      seq=[d[i],s[i]]+list(1+s[i]+np.flatnonzero(arr))
      cur+=mass*np.eye(4)[tags(*seq[h-1:h+2])]
    np.testing.assert_allclose(cur,prob[i],rtol=0.,atol=2.e-15)
    assert abs(miss-tail[i])<2.e-15
 def test_prefix(self):
  cut=day('2016-01-01');s=cut+np.arange(20)
  ds=np.arange(cut-90,cut+24)
  cal=[ds[weekday(ds)<5],ds[weekday(ds)<=3]]
  b,_=law(cal,s,cut)
  for j in (0,-1):
   for mods in [[x[x<s[j]] for x in cal],[np.unique(np.r_[x[x<s[j]],np.arange(s[j],s[j]+22)]) for x in cal]]:
    t,_=law(mods,s[[j]],cut)
    for h in H:np.testing.assert_equal(t[h],b[h][[j]])
  for i,t in enumerate(cal):
   d=earlier(t,s)
   for k,v in enumerate(marker(d,s)):
    np.testing.assert_allclose(b[1][:,i,k,:,2:].sum(-1),np.broadcast_to(v[:,None],(len(s),5)),atol=1.e-12)
 def test_early(self):
  ds=np.arange(100,111)
  a,z=calendar([ds],ds,100,1)
  assert a['n']==9 and z[0,0]==1
  assert calendar([ds],ds[5:],105,1)[0]['train']==4
  assert earlier(ds,ds[:1])[0]==99
  A=np.eye(4)[Apath(ds,ds-1,1)]
  np.testing.assert_equal(empirical(ds[:1],ds,ds-1,1,A),A)
  np.testing.assert_equal(empirical(ds[[0,5]],ds,ds-1,1,A),np.eye(4)[tags(ds-1,ds,ds+5)])
  with self.assertRaises(ValueError):weight([ds[:0]],100)
if __name__=='__main__':unittest.main()
