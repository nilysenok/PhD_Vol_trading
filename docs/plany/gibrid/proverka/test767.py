from core767 import *
import unittest
def exercise(I,D,C):
 rows=[([U,U,x*U],den,DQ(c),i,DQ(d),1) for i,d,c,x in zip(I,D,C,[-1,-1,1,1])]
 model=prepare(rows,2);assert model['rank']==1
 return slopes(model,rows)
class Test(unittest.TestCase):
 def test_freq(self):
  u,n,m,t,p=exercise([0,0,1,1],[0,0,1,1],[1]*4)
  assert u==m==0 and n==t<0 and p>0
 def test_marks(self):
  u,n,m,t,p=exercise([0,1,0,1],[0,1,0,3],[1]*4)
  assert u==n==p==0 and m==t<0
 def test_background(self):
  u,n,m,t,p=exercise([0,1,0,1],[0,1,0,1],[2,2,1,1])
  assert u==t>0 and n==m==p==0
 def test_compensation(self):
  u,n,m,t,p=exercise([0,0,1,1],[0,0,1,1],[2,2,1,1])
  assert u==-n>0 and m==t==0
 def test_both(self):
  u,n,m,t,p=exercise([0,1,1,1],[0,1,3,3],[4,4,1,1])
  assert n<0 and m<0 and t>0
 def test_actions(self):
  unique()
  a=np.zeros((1,2,32),int);a[0,0,0]=1;a[0,0,7]=U
  F=np.ones((1,2))
  model=dict(beta=[DQ(0)]*9,sigma=DQ(1),m=DQ(2),p=DQ('0.4'))
  for status in (True,False):
   pred,b,x,cap,prob=apply(a,'l',F,model,list(map(DQ,[0,-2,0,1,2])),status)
   if status:assert pred[0,0,2]==4 and cap.all(2)[0,0] and prob[0,0,1]==1
   else:assert (pred==1).all()
   assert (pred[0,1]==1).all() and (prob[0,1]==.5).all()
 def test_protect(self):
  r=([U,1],den,DQ(1),1,DQ(1),3)
  with self.assertRaises(AssertionError):prepare([r],3)
  s=np.arange('2015-01-03','2015-01-08',dtype='datetime64[D]')
  a=np.arange(160).reshape(-1,32)
  np.testing.assert_equal(query([(s,a)],s[:4]),query([(s[:3],a[:3])],s[:4]))
  assert calibrated(1.,.5,2.)==calibrated(2.,1.,4.)
if __name__=='__main__':unittest.main()
