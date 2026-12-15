from run774 import *
import unittest,itertools
d=np.datetime64('2014-06-02')
def sample(v,peers=9,coord=(0,13,25,38),m=None,extra=0,day=d):
 def rec(vals):
  z=[None]*50
  for i,t in zip(coord,vals):z[i]=t
  return {day:(sum(x*x for x in vals)+extra,z)}
 return [rec(v)]+[rec([1]*len(v) if m is None else m) for _ in range(peers)]
class Test(unittest.TestCase):
 def test_orders(self):
  for j,vec in enumerate(patterns):
   x=one(sample(vec),d)[0];assert x[0]==1 and x[45+j]==unit and x[50]==x[45]
  v=[-3,1,7,5];x=one(sample(v),d)[0]
  assert abs(x[50]-x[45])<=1
  for j,p in enumerate(patterns):
   q=sum(i*i for i in v)
   k=q+2*sum(v[i]*v[l]*p[i]*p[l] for i,l in itertools.combinations(range(4),2))
   assert abs(x[45+j]-F(unit*k,4*q))<=1
 def test_diag(self):
  v=[1,4,7];m=[2,-3,4];x=one(sample(v,coord=[0,1,2],m=m),d)[0]
  e=sum(sum(i*j*t for i,j,t in zip(v,m,s))**2 for s in itertools.product([-1,1],repeat=3))
  assert x[51]==round(F(unit*e,8*29*66)) and x[49]>0 and x[0]==0
  z=one(sample([10**12,0,0,0]),d)[0]
  assert z[52:]==[0,0,0] and z[51]==unit
 def test_mask(self):
  assert one(sample([3]*4,8),d)[0][1]==0
  z=one(sample([3]*4,9,m=[0]*4),d)[0]
  assert z[:3]==[0,4,4] and z[44]==unit and z[50]==0
  assert one(sample([0]*4),d)[0]==[0]*55
  z=one(sample([3]*4,9,day=BAD),BAD)[0];assert z[43]==sum(z)==unit
 def test_gap(self):
  t=d+np.array([600,610,630,640],dtype='timedelta64[m]')
  q,x=prices(np.array([d]),t,np.array([2.,2.,4.,5.]))[0]
  assert x[:4]==[0,None,None,round(10**10*np.log(1.25))]
  assert q==x[3]**2+round(10**10*np.log(2.))**2
  rows=sample([2,4,7],10,[0,1,3]);rows[1][d][1][0]=None;rows[2][d][1][3]=None
  assert one(rows,d)[0][7]==1
 def test_prefix(self):
  a=sample([1,1,1,2]);s=d+1
  x=query(history(a,[d]),np.array([d,s]))
  assert not x[0].any() and x[1].any()
  for f in (2,137):
   for r in a:r.update(sample([f]*4,day=s)[0])
   np.testing.assert_equal(query(history(a,[d,s]),np.array([d,s])),x)
 def test_ties(self):
  assert distribute([T(1)]*7,7)==[unit//7+1]+[unit//7]*6
if __name__=='__main__':unittest.main()
