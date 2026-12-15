from core786 import *
import unittest
class Test(unittest.TestCase):
 def test_gaussian(self):
  wc=np.array([a,b,c,d])
  coeff=-np.diff(np.pad(wc,((0,0),(1,1))),axis=1)
  np.testing.assert_equal(wc.sum(1),[10,12,12,10])
  np.testing.assert_equal((wc**2).sum(1),20)
  for v in [-1,1]:np.testing.assert_equal((coeff==v).sum(1),4)
  def gauss(k,profile,reverse=False,common=False):
   l=wc[k];r=l[::-1] if reverse else l
   phase=2*l.sum()+3*r.sum()
   noise=16+2*coeff[k,-1]*(-coeff[k,0]) if common else 16
   var=sum(l*l*profile)+sum(r*r*profile)+noise
   return phase,var
  flat=np.ones(9);trend=flat+np.arange(9)
  assert gauss(0,flat)==gauss(3,flat)!=gauss(1,flat)
  assert gauss(0,trend)!=gauss(3,trend) and gauss(0,trend,True)==gauss(3,trend,True)
  assert gauss(0,flat,common=True)!=gauss(3,flat,common=True)
  flat[5]+=10
  assert gauss(0,flat)!=gauss(3,flat)
  z=np.linspace(.1,6,30)
  np.testing.assert_allclose((np.cos(wc[0,:,None]*z)-np.cos(wc[3,:,None]*z)).sum(0),4*(1-np.cos(z))**2*(1+np.cos(z)),atol=1.e-14)
 def test_mask(self):
  row=list(range(50));q=sum(z*z for z in row)
  assert one(row,q,0)[:3]==[0,4,0] and one(row,q,q)[:3]==[1,4,2]
  assert one([0]*50,0,1)[2]==2
  row[5]=None;assert one(row,q,q)[:3]==[1,3,1]
  row[18]=None;assert one(row,q,q)[:3]==[1,2,0]
 def test_truncate(self):
  ds=BAD+np.arange(-30,25);z=[(51,[1]*50) for t in ds]
  x=compute(ds,z,'IRAO',range(len(ds)))
  assert not x[:22,0].any() and not x[30:53,0].any() and x[53,0]
  z[28:]=[(0,[None]*50) for t in ds[28:]]
  np.testing.assert_equal(x[:28],compute(ds,z,'IRAO',range(28)))
  np.testing.assert_equal(x[:28],compute(ds[:28],z[:28],'IRAO',range(28)))
  assert not query([(ds,x)],ds[:1]).any()
if __name__=='__main__':unittest.main()
