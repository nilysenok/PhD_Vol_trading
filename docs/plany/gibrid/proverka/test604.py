import unittest
from test603 import Severity,Check,Odds,Repeat
from core604 import *
class Depth(unittest.TestCase):
 def test_equal(self):
  for z in (0.,4.):self.assertEqual(geometry(z,[1.]*16)[5:],[0.]*9)
  x=geometry(14.,[1.]*16)
  self.assertEqual(x,[120,10.,4.,0.,10.,1.,0.,9.,10.,0.,0.,1.,0.,9.])
  x=geometry(14.,[1.]*15+[None])
  self.assertEqual(x[:5],[105,10.,4.,1.25,8.75])
  x=geometry(14.,[None]*16);self.assertEqual(x[3:5],[10.,0.])
 def test_integral(self):
  e=10;peers=list(range(13))+[19,25,None]
  x=geometry(14.,peers)
  for ch in range(3):
   occ=0
   for k in range(e):
    above=sum(a>k for a in peers if a is not None);below=15-above
    occ+=[above*(above-1)//2,above*below,below*(below-1)//2][ch]
   self.assertAlmostEqual(x[5+ch],occ/120)
  np.testing.assert_array_equal(x,geometry(14.,list(reversed(peers))))
 def test_maturity(self):
  data=[(np.array([j]),np.array([20 if j else 19]),np.array([6.+j]),np.array([0])) for j in range(17)]
  rows=list(marked(data))
  self.assertEqual(rows[1][-1][0,0],105)
  self.assertEqual(rows[0][-1][0,0],0)
  backwards=list(marked(data[::-1]))
  for a,b in zip(rows,reversed(backwards)):np.testing.assert_array_equal(a[-1],b[-1])
 def test_support(self):
  for n in (0,21,22):
   x=np.arange(n)%2;z=x+5
   s,f=estimate(z,x,x,'S')
   self.assertEqual(s['ready'],n==22)
   if n<22:np.testing.assert_array_equal(f,1.)
   for L in (x*0,x*0+1):
    s,f=estimate(z,x,L,'G')
    self.assertFalse(s['ready']);np.testing.assert_array_equal(f,1.)
   self.assertFalse(estimate(z,x*0,x,'I')[0]['ready'])
 def test_identity(self):
  for r in (0.,.1,1.):
   n=100;rate=.32;mean=3.;theta=mean*rate
   k=3;t=21.;size=10
   f=(k+sqrt(n)*rate)/(size+sqrt(n))
   a=(t+sqrt(n)*rate*mean)/(k+sqrt(n)*rate)
   self.assertAlmostEqual(f*a,(t+sqrt(n)*theta)/(size+sqrt(n)))
 def test_no_s(self):
  z=np.arange(32)%4+3.;k=np.arange(32)%8
  hist=np.array([geometry(v,[0.]*16) for v in z])
  a,s=predict(z,k,hist,np.ones(3),np.array([[7,2],[6,1],[-1,-1]]),'S')
  self.assertFalse(s['R'][0]['ready']);self.assertTrue(s['T'][0]['ready'])
  np.testing.assert_array_equal(a[2],1.)
  self.assertEqual(BIT,dict(S=2,G=0,I=1))
if __name__=='__main__':unittest.main()
