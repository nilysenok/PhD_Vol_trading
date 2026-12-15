from core780 import *
import unittest
class Test(unittest.TestCase):
 def test_clock(self):
  d=np.datetime64(BAD,'D')+np.arange(-5,25)
  y=np.ones(30);y[5]=np.nan;y[6]=0
  x=np.ones((30,2))
  ax=[(d,y),(np.delete(d,3),np.ones(29))]
  r=receipts(d,ax,x,1)
  assert r[4,1,0]==3 and not r[5:7,0].any()
  assert r[7,0,0]==7
  a,b,c=carriers(r,np.arange(30),1)
  assert 4 not in a and min(c)>=7
  assert [len(t) for t in carriers(r,np.arange(2),22)]==[0]*3
  for k in (1,9,20):
   short=[(s[s<d[k]],u[s<d[k]]) for s,u in ax]
   np.testing.assert_equal(r[:k],receipts(d[:k],short,x[:k],1))
   fake=[(s,np.where(s>=d[k],1e5,u)) for s,u in ax]
   f=x.copy();f[k:]=3
   np.testing.assert_equal(r[:k],receipts(d,fake,f,1)[:k])
 def test_parts(self):
  x=np.arange(17)-8
  p,q,d=parts(x,x)
  assert p==0 and q==d>0 and parts(x,-x)==(0,-q,-q)
  assert parts([1]*17,[2]*17)==(578,0,578)
 def test_ties(self):
  for k in 'PQ':
   assert check(k,24,[192,48,24],12,8,3,2,0)==(1,1,1,1)
   for b in (11,13):assert check(k,24,[192,48,24],b,8,3,2,0)==(1,1,0,1)
   assert check(k,24,[192,49,24],12,8,3,2,0)[0]==0
   assert check(k,24,[192,0,0],12,8,3,2,0)==(1,1,0,0)
   assert check(k,0,[0,0,0],0,0,0,0,0)==(0,0,0,0)
  assert check('D',24,[0,48,24],0,5,4,2,3)==(1,1,1,1)
  assert check('D',24,[0,48,24],0,4,4,2,3)==(1,1,0,0)
if __name__=='__main__':unittest.main()
