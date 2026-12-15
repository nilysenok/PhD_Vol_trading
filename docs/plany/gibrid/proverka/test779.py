from run779 import *
import unittest
class Test(unittest.TestCase):
 def test_both(self):
  s=np.arange(3,10)
  target=np.stack([s+1,s+2],axis=1)
  m=target<=9;m[1,1]=False
  p=np.ones_like(m,float);y=p*2
  y[2,0]=.5
  z=np.zeros((10,2,6),int);z[:,0,0]=16*U;z[4,0,0]*=2;z[2,0,0]*=3
  addr=np.zeros((len(s),42),int)
  addr[:,0]=s;addr[:,1]=s-1;addr[:,21]=s-2
  g=np.array([agg([j-1,j-2],[j-3],np.pad(z,((0,0),(0,15),(0,0))))[:2] for j in s])
  ans=evaluate(s,target,m,y,p,addr,g,z)
  den,n,act,err,G,x,a,r,t=ans
  assert n.tolist()==[6,4] and r[4,0,0]*t[4,0,0]<0
  for d in range(10):
   u=Fraction()
   for j,v in enumerate(s[:6]):
    if target[j,0]==d:continue
    for ix,k in [(v-1,1),(v-2,1),(v-3,-2)]:
     if ix!=d:u+=Fraction(k*int(z[ix,0,0])*ratio(y[j,0],1),2*16*U*U*12)
   assert u*den==G[0,0]-r[d,0,0]-t[d,0,0]
  assert len(list(report(ans,['A','B'])))==27
 def test_edge(self):
  assert sign(1,2,2)==sign(-2,-1,2)==0
  assert sign(1,2,1)==1 and sign(-2,-1,1)==-1
  with self.assertRaises(AssertionError):valid(5,np.array([5]),np.array([4]))
  with self.assertRaises(AssertionError):valid(5,np.array([7]),np.array([5]))
  assert ratio(1,8192)+U==122070312
if __name__=='__main__':unittest.main()
