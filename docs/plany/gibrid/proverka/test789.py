from core789 import *
from test786 import Test
import unittest
class Bands(unittest.TestCase):
 def test_matrix(self):
  for k in (1,5,50):
   for b in (-.5,.5):
    x=np.eye(k);u=np.arange(1,k+1)*np.pi/(k+1)
    x+=np.diag(np.full(k-1,b),1)+np.diag(np.full(k-1,b),-1)
    np.testing.assert_allclose(np.linalg.eigvalsh(x),np.sort(1+2*b*np.cos(u)),atol=1e-14)
  assert daily(2,[1,-1],22)==[1,1,2*unit,-2*unit]
  assert daily(2,[1,None,-1],22)==[1,0,2*unit,0]
  assert daily(0,[0]*50,22)==[1,49,0,0]
 def test_fit(self):
  z=[(2,i+1,-i) for i in range(24)]
  p,_,e,m=fit(z)
  assert p['M']==p['V']==p['D']==half
  assert fit([(2,i+1,0) for i in range(24)])[0]['V']==0
  z.append((1,1000,1000))
  p,B,e,m=fit(z)
  assert B[0]<0<B[1] and p['D']==0
  assert fit([(k,2*x+8,2*y+9) for k,x,y in z])[0]==p
  for i in range(len(z)):
   cut=z[:i]+z[i+1:];assert score(moments(*sums(cut)),p['D'])<=moments(*sums(cut))[0]
  for b in p.values():
   t=0
   for k in set(row[0] for row in z):
    a=[x+b*y for l,x,y in z if k==l]
    t+=sum((v-F(sum(a),len(a)))**2 for v in a)
   assert t==score(m,b)
 def test_future(self):
  ds=BAD+np.arange(-30,20)
  t=np.repeat(ds,2)+np.tile(np.array([600,610],dtype='timedelta64[m]'),50)
  p=np.arange(100)+10.
  def data(t,p):
   d=np.unique(t.astype('datetime64[D]'));return matrix(d,t,p,np.ones(len(d)),'IRAO')
  a=data(t,p)[:28];np.testing.assert_equal(a,data(t[:56],p[:56]))
  p[56:]+=1;np.testing.assert_equal(a,data(t,p)[:28])
if __name__=='__main__':unittest.main()
