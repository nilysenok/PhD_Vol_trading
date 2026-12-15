from core757 import *
import unittest
class Test(unittest.TestCase):
 def test_window(self):
  ds=np.arange(80);q=np.arange(80)*1.e-12;s=np.array([50,51])
  for h in H:
   a=windows([(ds,q)],s,h)
   assert a[0,0,:,1].tolist()==[50+h-23,45+h-23]
   for j,d in enumerate(s):
    for y in [q[:d],np.where(ds>=d,np.nan,q)]:
     np.testing.assert_equal(windows([(ds[:len(y)],y)],s[[j]],h),a[[j]])
   assert a[0,0,1,2]==sum(range(23,45))
  q[47]=np.nan
  assert (windows([(ds,q)],s,22)<0).all()
 def test_scale(self):
  a=[[22,2,22],[22,0,22]]
  q=one(a,1.e-12)
  assert q[2]>0 and q[3]<0 and q[6]==q[2] and q[7]==0
  b=one([[2*u for u in t] for t in a],2.e-12)
  assert b==q
  assert one([[-1]*3]*2,.3)==(0.,)*8
 def test_fit(self):
  assert fit([],5)==[0]*8
  assert root([M],[0],[M],[1])==0
  assert root([M,-M],[0,0],[0,M*40],[1,1])==B//8
  assert root([M],[0],[M*40],[1])==-B//8
  p=root([M],[0],[2*M],[1])/B
  assert abs(2-1/(1+p)+22*p)<1.e-14
  with self.assertRaises(AssertionError):fit([(np.array([3]),np.array([0]),np.array([5]),[[0]*8],[M],[1])],5)
 def test_gain(self):
  x=np.array([[[.4,.1,.2,-.5,.9,.03,0.,-.1]]])
  b,k=issue([B//8]*8,x)
  r=.9
  np.testing.assert_allclose(np.log1p(k/(1+b[:,:,:1]))-r*k,(np.log1p(b)-r*b)[:,:,1:]-(np.log1p(b)-r*b)[:,:,:1],atol=1.e-15)
  assert abs(b).max()<=.375
if __name__=='__main__':unittest.main()
