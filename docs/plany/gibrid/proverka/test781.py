from run781 import *
import unittest
class Test(unittest.TestCase):
 def setUp(self):
  self.a=np.array([[7,2,1],[1,1,-1],[4,2,1],[-1,3,11],[1,-1,13]],object)
  self.b=np.array([[8,1,1],[8,2,2],[5,11,0],[-1,0,9],[7,2,4]],object)
 def test_time(self):
  x,y=self.a,self.b
  R,C=matrix(x,y);R1,C1=matrix(y,x)
  assert np.array_equal(C,matrix(x+4,y-8)[1])
  assert np.array_equal(C,matrix(x+[4,3,1],y-8)[1])
  for a,b in [(R,R1),(C,C1)]:
   v=layers(a)[0];w=layers(b)[0]
   assert np.array_equal(v[:2],w[:2]) and np.array_equal(v[2:],-w[2:])
   assert any(v[2:])
 def test_delete(self):
  x,y=self.a,self.b
  d=np.arange(5);t=d+2
  for date,n,c in deleted(x,y,d,t,x.T@y):
   keep=(date!=d)&(date!=t)
   assert n==sum(keep) and np.array_equal(c,matrix(x[keep],y[keep])[1])
   if date==2:assert n==3
   for j in range(3):
    left=np.arange(3)!=j
    u=matrix(x[keep][:,left],y[keep][:,left])[1]
    direct=[u.sum()-u.trace(),2*u.trace()-u.sum(),*(u.sum(1)-u.sum(0))]
    assert list(np.delete(layers(c)[1][:,j],j+2))==direct
 def test_short(self):
  for n in range(4):
   x=self.a[:n];y=x*0
   r,u=study(x,y,np.arange(n),np.arange(n)+1,['a','b','c'])
   assert all(t['Z']==0 and t['T']==t['days'] for t in r)
   assert all(t['TJ']==r[0]['days'] for t in u)
 def test_both(self):
  for i in (-1,1):
   assert judge([i,i,i,0,i])==(i,3,i)
   assert judge([i,i,i,0,-i])==(-i,0,0)
   assert judge([i,i,i,0,0])==(0,0,0)
if __name__=='__main__':unittest.main()
