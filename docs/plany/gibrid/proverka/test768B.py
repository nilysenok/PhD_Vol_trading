from core768B import *
import unittest
class Verify(unittest.TestCase):
 def test_equal(self):
  n=(0,)*8
  assert moment(n)==moment((30,)+(0,)*7)==(0,0)
  assert moment((1,)*8)==(2,0)
 def test_odd(self):
  base=[1,2,2,1,3,1,2,3]
  mean=0
  for t,w in terms(base):
   z=[a+t*j for a,j in zip(base,sigma)]
   for k in range(3):np.testing.assert_equal(np.array(z).reshape(2,2,2).sum(k),np.array(base).reshape(2,2,2).sum(k))
   mean+=w*Fraction(-sum(h*f for h,f in terms(z)),sum(f for _,f in terms(z))*sum(z))
  assert mean==0
 def test_switch(self):
  rng=np.random.default_rng(763)
  a=rng.integers(0,2,size=(50,5)).tolist()
  b=channels(a);c=channels(a[::-1]);d=channels([[x,y,z,j,i] for x,y,z,i,j in a])
  assert b[-1] and c[-1]==-b[-1] and c[30:40]==b[40:50]
  assert b[-2] and d[-2]==-b[-2]
 def test_market(self):
  ext=[(0,0,0)]*50
  seq=[[x]*50 for x in [-1]*5+[0]*5]
  assert market(1,ext,seq[:-1])[0]==[0]*53
  u=market(1,ext,seq)
  assert u[0][20]==50 and u[-1][21]==50 and u[-1][10]==50
  assert market(BAD,ext,seq)[0]==[0]*53
  ext[3]=None
  assert market(1,ext,seq)[0][0]==49 and market(1,ext,seq)[0][31]==45
 def test_gap(self):
  s=pd.to_datetime(['2015-01-03 10:00','2015-01-03 10:20','2015-01-03 10:30'])
  g,_=grid(pd.DataFrame(dict(begin=s,end=s,close=[1.,2.,2.])))
  assert next(iter(external([g]*3).values()))[:3]==[None,None,(0,0,0)]
 def test_prefix(self):
  self.assertRaises(ValueError,limits,2019)
  assert len(limits(2018))==4
  s=np.arange('2015-01-03','2015-01-09',dtype='datetime64[D]')
  ds=np.delete(s,1);a=np.arange(53*len(ds)).reshape(-1,53)
  obs=query([(ds,a)],s[:4])
  np.testing.assert_equal(obs[1],obs[2])
  np.testing.assert_equal(obs,query([(ds[:2],a[:2])],s[:4]))
  a[2:]=0;np.testing.assert_equal(obs,query([(ds,a)],s[:4]))
if __name__=='__main__':unittest.main()
