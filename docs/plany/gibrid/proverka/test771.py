from core771 import *
import unittest,cmath
def moment(x):return sum(cmath.exp(1j*t) for t in x)/len(x)
def check(g,u,v,k=1):
 a,b,h=map(np.asarray,zip(*[(j+r,k*j+t,j) for j in g for r in u for t in v]))
 return np.cov(a,b,bias=True)[0,1],moment(a)*moment(-b)-abs(moment(h))**2*moment(a-b)
class Verify(unittest.TestCase):
 def test_skew(self):
  g=[0,0,1,3]
  v,d=check(g,[1,1,4],[0,2])
  assert abs(v-np.var(g))<1e-14 and abs(d)<1e-14
  w,e=check(g,[1,1,4],[0,2],2)
  assert abs(w-2*v)<1e-14 and abs(e)>0.001
 def test_spurious(self):
  g=[i+j for i in [1,2] for j in [-1,1]]
  v,d=check(g,[2,3],[-1,0,3])
  assert abs(v-1.25)<1e-14 and abs(d)<1e-14
  assert abs(moment([0,np.pi]))<1e-15
 def test_axis(self):
  s=np.arange('2015-01-18','2015-01-25',dtype='datetime64[D]')
  axes=[(s,1.+np.arange(len(s))*i) for i in range(17)]
  a=morning(axes,s)
  assert not a[:2].any() and a[3,:,0].sum()==1 and a[3,NAMES.index('IRAO'),0]==1
  assert (a[2,0]!=a[2,1]).any()
  np.testing.assert_equal(a[:5],morning([(d[:4],x[:4]) for d,x in axes],s[:5]))
  axes[0][1][4:]=0
  np.testing.assert_equal(a[:5],morning(axes,s[:5]))
  axes[0]=(s[1:],axes[0][1][1:])
  assert morning(axes,s)[2,:,0].sum()==1
 def test_stats(self):
  a=np.array([codes([k*U]*16)+[16,1,2] for k in range(4)])
  z,ok=summary(a)
  assert z['v0']==1.25 and z['rank']==1 and z['dv']==z['di']==z['dr']==0
  assert summary(a[:1])[0]['rank']==0 and not any(summary(a[:0])[0].values())
  assert not ok
 def test_complex(self):
  a=np.array([codes([i*k*U//10 for i in range(16)])+[16,1,2] for k in [0,1,1,2,4,7]])
  z,_=summary(a)
  y=np.array([a[:,i]/(8*U) for i in (1,2,3,4,6,7)])
  d=[moment(y[j*2])*moment(-y[j*2+1])*moment(-y[j+4]) for j in range(2)]
  obs=d[0]*abs(moment(y[5]))**2-d[1]*abs(moment(y[4]))**2
  assert abs(complex(z['dr'],z['di'])-obs)<1e-11
if __name__=='__main__':unittest.main()
