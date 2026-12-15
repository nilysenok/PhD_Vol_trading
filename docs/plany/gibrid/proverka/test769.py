from core769 import *
import unittest
class Verify(unittest.TestCase):
 def test_pair(self):
  x=np.zeros(53,int)
  assert not any(encode(x))
  x[18]=x[28]=1;x[10:18]=1;x[20:28]=3
  x[51]=-150000000
  assert encode(x)==[1]+[5000]*3+[2500]*3+[5000]*3+[2500]*3+[-2]
  x[51]=50000000
  assert encode(x)[-1]==0
 def test_weights(self):
  q=np.ones(14,dtype='<i8');p=np.repeat(q[None],2,0)
  assert distribution(q,p)==(False,0.,2.,2.,2/24)
  p[:,-1]=[10001,-9999];assert distribution(q,p)[0]==False
  p[1,-1]=1;assert distribution(q,p)[0]
  assert inspect(p,[],np.ones(2,bool))['actions']==0
 def test_donors(self):
  m=np.ones((1,11),bool);v=np.ones_like(m,int)
  v[0,-1]=2
  a,b=donors(m,v);assert a[0,0]==10 and b[0,0]==9 and b[0,-1]==0
  m[0,3]=False
  assert donors(m,v)[1][0,0]==8
  self.assertRaises(AssertionError,archive,[(0,1,[1],10,10,1)],1)
 def test_time(self):
  s=np.arange('2015-01-03','2015-01-08',dtype='datetime64[D]');d=np.delete(s,1)
  a=np.zeros((4,53),int);a[:,10:30]=2;a[:,51]=np.arange(4)*10**10
  z=features(query([(d,a)],s[:4]))
  assert not z[0].any()
  np.testing.assert_equal(z[1],z[2]);np.testing.assert_equal(z,features(query([(d[:2],a[:2])],s[:4])))
  a[2:]=0;np.testing.assert_equal(z,features(query([(d,a)],s[:4])))
 def test_calendar(self):
  d=np.arange('2015-01-15','2015-01-27',dtype='datetime64[D]')
  z=pd.DataFrame([(nm,t,1.) for nm in NAMES for t in d],columns=['ticker','date','rv'])
  y,v,m=label(z,d,1)
  assert not m[4,NAMES.index('IRAO')] and y[4,NAMES.index('IRAO')]==1
if __name__=='__main__':unittest.main()
