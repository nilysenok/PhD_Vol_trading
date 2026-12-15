import unittest
from test605 import Check,Odds,Repeat,Severity,Bridge
from core607 import *
from itertools import permutations
def records(n=27):
 a=np.arange(n)
 s=np.datetime64('2014-10-01')+a
 out=[]
 for i in range(17):
  h=(a+i)%2;d=(a//2+i)%2
  out.append((s.copy(),s+5,.5+d,a%8,s+2,.5+h,np.ones(n),h,d))
 return out
class Joint(unittest.TestCase):
 def test_triple(self):
  data=records()
  for i,key in enumerate([0,1,4,0,1],1):
   data[i][key][0]-=np.timedelta64(1,'D')
   if i<5:data[i][key][1]-=np.timedelta64(1,'D')
  data[0][7][2]=-1
  fit=aligned(data)
  self.assertEqual(fit[0][-1][0,1],11);self.assertEqual(fit[0][-1][1,1],12)
  self.assertEqual(fit[0][-1][2,0],0);self.assertEqual(fit[1][-1][2,1],15)
  self.assertEqual(fit[0][-1][1,0],sum(1<<j for j in range(5,17)))
 def test_ordered(self):
  data=aligned(records())
  for i,rec in enumerate(data):
   a=distributions(*rec[-3:])
   donors=[j for j in range(17) if i!=j]
   mat=np.zeros((2,2))
   for j,k in permutations(donors,2):mat[data[j][7][0],data[k][8][0]]+=1
   np.testing.assert_array_equal(mat/240,a[0,4])
 def test_support(self):
  for n in (0,21,22):
   s,v,z,k,w,y,f,a,b,peers=aligned(records(n))[0]
   for sig in 'IMB':
    model=estimate(z,feature(k,sig),a,b,sig,peers)
    self.assertEqual(model[0]['ready'],n==22)
    K=np.column_stack([k,k])
    out,mask=issue(f,K,sig,model)
    np.testing.assert_array_equal(out[:,0],out[:,-1])
 def test_permutation(self):
  data=records()
  for a,b in zip(aligned(data),aligned(data[::-1])[::-1]):
   np.testing.assert_array_equal(a[-1][:,1:],b[-1][:,1:])
 def test_identical(self):
  s,v,z,k,w,y,f,a,b,peers=aligned([records()[0]]*17)[0]
  for sig in 'IMB':
   model=estimate(z,feature(k,sig),a,b,sig,peers)
   self.assertTrue(model[0]['ready'])
   np.testing.assert_array_equal(model[2][:,0],1.)
 def test_cold_donors(self):
  data=records()
  for rec in data[1:]:rec[7][:]=0;rec[8][:]=0;rec[2][:]=.5
  s,v,z,k,w,y,f,a,b,peers=aligned(data)[0]
  stat,entries,factor=estimate(z,feature(k,'B'),a,b,'B',peers)
  self.assertTrue(stat['ready']);self.assertTrue(np.isfinite(factor).all())
if __name__=='__main__':unittest.main()
