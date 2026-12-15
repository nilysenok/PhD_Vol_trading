import unittest,pandas as pd
from core766 import *
from core765 import angles
class Verify(unittest.TestCase):
 def test_spectrum(self):
  for g,r in [([[1,1],[1,1]],(1,1,1.,0.)),([[1,0],[0,1]],(2,1,1.,1.)),([[1,1,2],[1,2,3],[2,3,5]],(2,2,float(mp.sqrt(5)),0.))]:
   self.assertEqual(spectrum(mp.matrix(g)),r)
 def test_zero(self):
  self.assertEqual(angles(0,0,1)[:4],(U,U,0,U))
  x=np.zeros((4,1,32),int);x[:,:,0]=1;x[1,:,1]=1;x[3,:,2]=9
  for k,n in zip('lsw',[4,1,1]):
   self.assertEqual(usable(x,k).sum(),n);self.assertEqual(geometry(x,k)[0][-1],0)
 def test_product(self):
  self.assertEqual([rn(t,2) for t in [-5,-3,-1,1,3,5]],[-2,-2,0,0,2,2])
  a=[1]*32;a[7]=-3;a[8]=U//2
  self.assertEqual(design(a,'w')[0][-1],-2)
 def test_calendar(self):
  s=np.arange('2015-01-03','2015-01-09',dtype='datetime64[D]')
  raw=pd.DataFrame([(name,pd.Timestamp(day),1.) for name in NAMES for ix,day in enumerate(s) if (name,ix)!=(NAMES[0],1)],columns=['ticker','date','rv'])
  j=raw[['ticker','date']].copy();j['jump']=0.5
  with self.assertRaises(AssertionError):join(raw,j.iloc[::-1])
  y,v,m,pos,o=settle(join(raw,j),s,1)
  self.assertFalse(m[-1].any());self.assertNotEqual(v[0,0],v[0,1])
  a=extract(s,v,m&(v==s[2]),pos,o)
  rec,c=aggregate([a]);self.assertEqual((rec['positive'],rec['days'],rec['names']),(1,2,17))
  with self.assertRaises(AssertionError):aggregate([a],s[2])
 def test_trim(self):
  s=np.arange('2015-01-03','2015-01-09',dtype='datetime64[D]')
  a=np.arange(len(s)*32).reshape(-1,32)
  z=query([(s,a)],s[:4])
  np.testing.assert_equal(z,query([(s[:3],a[:3])],s[:4]))
  a[3:]=0;np.testing.assert_equal(z,query([(s,a)],s[:4]))
if __name__=='__main__':unittest.main()
