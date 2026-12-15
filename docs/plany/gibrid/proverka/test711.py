from core711 import *
import unittest,itertools
class K714(unittest.TestCase):
 def test_equal(self):
  q=np.repeat(np.array([2,4,8,16])[:,None],17,axis=1);m=np.full_like(q,8)
  a=event(q,m,np.arange(4))
  np.testing.assert_equal(a,[[0,0,0,0],[0,0,0,0],[0,1,0,0],[0,1,0,0]])
  q[2,3]=-1
  assert event(q,m,np.arange(4))[2,3]==0
 def test_enumerate(self):
  rng=np.random.default_rng(42)
  for n in range(4):
   for j in range(24):
    q=rng.choice([1,4,6,8,9,17],17)
    m=np.full(17,8);m[:n]=0
    a=event(q[None],m[None],np.array([16]))[0]
    b=[]
    for ext in itertools.product([1,4,6,9,17],repeat=n):
     q[:n]=ext
     b.append([(q[:16]>4).sum()>=8,max(q[:16])>16,min(q[:16])<2 and max(q[:16])>8])
    np.testing.assert_equal(a[1:],np.where(np.min(b,0)==np.max(b,0),np.min(b,0).astype(int),2))
    assert a[0]==n
 def test_no_self(self):
  d=np.arange('2014-12-01','2015-03-01',dtype='datetime64[D]')
  ax=[(d,np.ones(len(d))) for i in NAMES]
  u=present(ax,d[-5:])
  ax[2][1][:]=95
  np.testing.assert_equal(present(ax,d[-5:])[:,2],u[:,2])
  ax[0]=(d[:-2],np.ones(len(d)-2))
  assert present(ax,d[-1:])[0,2,0]==1
  ax[0]=(d,np.zeros(len(d)))
  assert present(ax,d[-1:])[0,2,0]==1
  ax[0][1][-2:]=1.
  assert present(ax,d[-1:])[0,2,0]==1
 def test_calendar(self):
  d=np.arange('2014-11-01','2015-04-02',dtype='datetime64[D]')
  dates=d[d>=np.datetime64('2015-01-01')]
  cal=[np.delete(d,66) if i==0 else d for i in range(17)]
  v=labels(dates,cal,dates[44])
  assert v[4,0,0]==dates[6] and np.isnat(v[-1]).all()
  assert np.isnat(v[18,NAMES.index('IRAO'),0])
  rng=np.random.default_rng(8)
  a=[(t,rng.random(len(t))) for t in cal]
  x=present(a,dates)
  for t,r in a:r[t>=dates[44]]*=15
  np.testing.assert_equal(x[:45],present(a,dates)[:45])
 def test_fraction(self):
  a=np.zeros((3,3),int)
  assert intervals(a)['sign'] is None
  a[1,1]=1;a[0,2]=5
  assert intervals(a)['sign']==0
  a[0,0]=1
  assert intervals(a)['sign']==1
  assert intervals(a[[1,0,2]])['sign']==-1
 def test_both(self):
  for y in [2016,2018]:
   d=np.arange('2014-02-01',f'{y+1}-01-01',3,dtype='datetime64[D]')
   rng=np.random.default_rng(5)
   a=[(d,rng.random(len(d))) for _ in NAMES]
   f=sample(a,y,'synthetic')
   assert len(f['gate'])==18 and len(f['rows'])==17*9*(1+4*(y-2015))
if __name__=='__main__':unittest.main()
