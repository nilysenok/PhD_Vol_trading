from core777 import *
import unittest
class Test(unittest.TestCase):
 def test_edge(self):
  s=np.datetime64(BAD,'D')+np.arange(55);y=np.ones(len(s));p=np.ones((len(s),4))
  r,w,k=personal(s,y,s,p)
  assert not w[0].any() and not r[0].any() and w[1,6]==0
  assert w[22,9]==21 and w[23,9]==20 and w[43,9]==0
  assert w[43,6]==w[43,10]==21 and w[43,13]==21
  assert w[44,13]==20
  np.testing.assert_equal(k[0][21:],k[2])
 def test_holes(self):
  s=np.datetime64(BAD,'D')+np.arange(55);d=np.delete(s,8);y=np.ones(len(d));p=np.ones((len(s),4))
  y[0]=np.nan;y[1]=0;y[22]=np.nan
  r,w,k=personal(d,y,s,p)
  assert not r[1].any() and r[2,0]==2 and r[10,0]==10
  assert not r[23].any() and r[24,0]==24 and w[24,4]==0 and w[25,4]==1
  np.testing.assert_equal(w[8],w[9])
  for l in [1,28,42]:
   t=d< s[l];rr,ww,_=personal(d[t],y[t],s[:l+1],p[:l])
   np.testing.assert_equal(ww,w[:l+1]);np.testing.assert_equal(rr[:l],r[:l])
   pp=p.copy();pp[l:]=8;yy=y.copy();yy[~t]=0
   np.testing.assert_equal(personal(d,yy,s,pp)[1][:l+1],ww)
 def test_ranks(self):
  a=[[U,U+10**6,0,0],[U,U-10**6,0,0]]
  assert measure(a)==[0,0,0]
  a[0][1]+=1;assert measure(a)==[1,0,0]
  x=[[U,i*U,i*i*U,i**3*U] for i in range(4)]
  assert measure(x)==[1,1,1]
  for t in x:t[2]=t[1]
  assert measure(x)==[1,0,0]
 def test_exact(self):
  assert code(1,[8192,1,1,1])[-1]==122070312
  assert code(3,[8192,1,1,1])[-1]==366210938
  assert code(1,[3,2,1,2])[2:4]==[U//2,-U//2]
  assert code(1,[3,1,1,1])[2:4]==[0,0]
if __name__=='__main__':unittest.main()
