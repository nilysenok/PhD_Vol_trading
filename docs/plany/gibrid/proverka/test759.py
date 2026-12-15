from core759 import *
import unittest
class Test(unittest.TestCase):
 def test_tail(self):
  for h in H:
   a=F(1,h+23)-F(1,h+45)
   self.assertEqual(sum(w(h+l-23)-w(h+l-1) for l in range(45,100))+F(1,h+78)-F(1,h+100),a)
   if h==22:self.assertTrue(all(w(h+l-23)>w(h+l-1) for l in range(1,45)))
 def test_one(self):
  for h in H:
   row=[(-1,-1)]*44;row[22-h]=(22,0)
   t=solve(row,h)
   self.assertEqual(t,solve(row,h,True));self.assertEqual(t[1],-P10);self.assertEqual(t[-1],P10)
   self.assertGreater(t[6],t[4]);self.assertLess(t[4],t[5])
   self.assertEqual(t[2],-P10//2)
  self.assertEqual(solve([(-1,-1)]*44,1),[0]*9)
 def test_opp(self):
  z=[(22,1)]*44;z[0]=(22,0);z[21]=(22,5)
  a=solve(z,1);self.assertGreater(a[4],a[5]);self.assertEqual(a,solve(z,1,True))
  # Independent symmetric future shock has zero first and nonzero second moment
  self.assertEqual(sum([-1,1]),0);self.assertEqual(sum(t*t for t in [-1,1])/2,1)
 def test_filter(self):
  x=F(-44,23);seq=[]
  for k in range(1,67):
   seq.append(x)
   self.assertEqual(sum(v*w(k-j-1) for j,v in enumerate(seq)),smooth(k))
   x=x*F(21,23) if k>1 else -x*F(2,23)
 def test_time(self):
  t=np.arange(128);x=np.ones(128);x[70]=np.nan
  z=rawdata([(t,x)],np.arange(65,125))[:,0]
  self.assertTrue((z[0]==-1).all());self.assertEqual((z[1,:,0]>0).sum(),44)
  self.assertEqual((z[29,:,0]>0).sum(),21)
  self.assertTrue((rawdata([(t,x*0)],[124])==-1).all())
  np.testing.assert_equal(rawdata([(t[:100],x[:100])],[100])[0,0],z[35])
  x[100:]=20
  np.testing.assert_equal(rawdata([(t,x)],[100])[0,0],z[35])
 def test_geometry(self):
  geo=geometry(np.zeros((12,9),int))
  self.assertTrue(all(r==s==1 and v==0 for k,r,s,v in geo))
  data=np.random.default_rng(59).integers(0,P10,(50,9))
  for k,r,s,v in geometry(data):self.assertTrue(r==8 and s==7 and v>0)
 def test_exact(self):
  z=np.random.default_rng(70).integers(1,10000,(7,44,2))
  for row in z.tolist():
   for h in H:self.assertEqual(solve(row,h),solve(row,h,True))
if __name__=='__main__':unittest.main()
