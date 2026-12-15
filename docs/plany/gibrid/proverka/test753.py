from core753 import *
from test744 import T,product,unittest
def testdate(s):return int(np.datetime64(s,'D').astype(int))
class Check(unittest.TestCase):
 def test_events(self):
  for p,h,n in [('2021-12-30','2021-12-31','2022-01-03'),('2020-07-02','2020-07-03','2020-07-06'),('2021-07-02','2021-07-05','2021-07-06'),('2015-11-25','2015-11-26','2015-11-27'),('2015-01-16','2015-01-19','2015-01-20'),('2015-12-31','2016-01-01','2016-01-04')]:
   for i,x in enumerate((p,h,n)):np.testing.assert_equal(civil(np.array([testdate(x)]))[0],np.eye(3)[i])
  assert not civil(np.array([testdate('2020-07-04'),testdate('2022-01-01')])).any()
 def test_small(self):
  s=testdate('2016-07-01')+np.arange(2)
  p=np.array([[.2,.7,.5,.75,1.],[0,0,0,0,0]])
  for h,z in scenario(s,p,(1,2,3)).items():
   for i,d in enumerate(s):
    out=np.zeros(3);tail=0.
    for a in product([0,1],repeat=5):
     w=np.prod(np.where(a,p[i],1.-p[i]))
     if sum(a)<h:
      tail+=w
      grid=d+np.arange(1,66)
      end=grid[(weekday(grid)<5)&~fest(grid)][h-1]
     else:end=d+np.flatnonzero(a)[h-1]+1
     out+=w*civil(np.array([end]))[0]
    np.testing.assert_allclose(z[i,22:25],out,atol=1.e-14)
    assert abs(z[i,-1]-tail)<1.e-14
 def test_prefix(self):
  cal=[np.arange(16000,16600,2),np.arange(16000,16600,2)]
  s=np.arange(16400,16440)
  z=panel(s,cal,16400)
  for b in [[t[t<16400] for t in cal],[np.arange(16000,16400,2),np.r_[np.arange(16000,16400,2),s]]]:
   for h,t in panel(s,b,16400).items():
    np.testing.assert_equal(t,z[h]);np.testing.assert_equal(t[:,0],t[:,1])
    assert len(geometry(t))==3
if __name__=='__main__':unittest.main()
