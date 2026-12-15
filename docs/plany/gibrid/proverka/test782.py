from run782 import *
from itertools import product,combinations
import unittest
def brute(a,b,d,t,drop=None):
 ans=[np.zeros((5,17,17),object) for _ in range(2)]
 count=[0,0]
 for i,j in combinations(range(len(t)),2):
  dates={d[i],d[j],t[i],t[j]}
  if drop in dates:continue
  k=int(len(dates)<4);count[k]+=1
  for l in range(5):ans[k][l]+=np.outer(a[i]-a[j],b[i,l]-b[j,l])
 def names(m):
  cols=m.sum(1);diag=m.diagonal(axis1=1,axis2=2)
  return np.stack([cols-diag,17*diag-cols],axis=1)
 return count,names(ans[0]),names(ans[1])
class Test(unittest.TestCase):
 def test_expectation(self):
  ab=[(a-b)*(b-c) for a,b,c in product([-1,1],repeat=3)]
  assert sum(ab)==-8
  assert sum((a-c)*(b-d) for a,b,c,d in product([-1,1],repeat=4))==0
 def test_values(self):
  for x,y in [([1.]*17,[1.]*17),([1.]*17,[3.]*17),([3.,1.,7.]*5+[1.,2.],[1.,2.,3.]*5+[1.,1.])]:
   facts=list(range(1,18))
   z=[round((F(v)/F(f)-1)*U) for v,f in zip(facts,y)]
   b=response(x,y,facts,z)
   assert (b[0]==b[3]+b[4]).all()
   if x==y:assert not b[2].any() and not b[4].any()
   if len(set(y))==1:assert max(abs(b[4]))<=1
 def test_enumerate(self):
  for n in range(9):
   d=np.arange(n);t=d+1
   a=(np.arange(n*17).reshape(n,17).astype(object)**3%179)-60
   b=np.array([[(v+i)**2 for i in range(5)] for v in a],object).reshape(n,5,17)
   k,r,s,w,h=split(a,b,d,t)
   (i,j),u,v=brute(a,b,d,t)
   assert k==i+j and r==j==max(n-1,0) and (s==u+v).all() and (w==v).all()
   for day,m,e in h:
    q,z,_=brute(a,b,d,t,day)
    assert m==q[0] and (e==z.sum(-1)).all()
if __name__=='__main__':unittest.main()
