from pre783 import *
from core592 import BAD
import unittest
class Test(unittest.TestCase):
 def test_window(self):
  p=np.arange(408).reshape(6,17,4)+1;y=np.arange(102).reshape(6,17)+5.
  assert not window(0,y,p,1).any()
  a=window(3,y,p,1)
  y[3:]=0;p[4:]=1
  np.testing.assert_equal(a,window(3,y,p,1))
  np.testing.assert_equal(a,window(3,y[:3],p[:4],1))
  for val in [0,np.nan]:
   y[2,2]=val;assert not window(3,y,p,1).any()
  data=pd.DataFrame(dict(ticker=NAMES,date=BAD,rv=1.))
  assert not one(np.array([u[0] for _,u in axis(data)]),*([np.ones(17)]*3)).any()
 def test_exclusion(self):
  a=np.ones(17);b=a*3;c=a*5
  assert not one(b,a,a,c)[:,1:].any()
  b[0]=1;c[0]=1
  u=one(b,a,a,c)[0]
  np.testing.assert_equal(u,[1,-U//4,round(-Fraction(U,3)),round(-Fraction(U,9)),round(-Fraction(U,12))])
 def test_graph(self):
  z=np.random.default_rng(42).integers(-U,U,(26,17,4))
  days=np.arange(26);old=[(days[:12],z[:12]),(days[12:],z[12:])]
  d,i,j,z=graph(old,5)
  assert warm(d) and d['minimum']==23 and d['c']==20 and d['k']==325
  assert (7,13) in set(zip(i,j))
  r=U+z[:,:,1]
  for mode in 'FPD':
   g,v,mu,m,t=solve(z[:,:,0],r,i,j,mode)
   q=np.roll(z[:,:,0],1,axis=1) if mode=='P' else z[:,:,0]
   pairs=[(u,w) for u in days for w in days if u<w and (mode=='D' or u+6!=w)]
   a,b=zip(*pairs);delta=q[list(a)]-q[list(b)]
   factor=Fraction(1,26*U*U) if mode=='D' else Fraction(13,len(pairs)*U*U)
   np.testing.assert_allclose(g,np.array((delta*(r[list(a)]-r[list(b)])).sum(0)*factor,float)/m,rtol=1e-14)
   np.testing.assert_allclose(v,np.array((delta**2).sum(0)*factor,float),rtol=1e-14)
 def test_issuance(self):
  x=np.ones((2,17,5),int);x[1]=0;xp=np.ones((2,17))
  f,b,_=issue(x,xp,[],[],1)
  assert (f==1).all() and not b.any()
  z=np.tile(np.array([U,-U]).reshape(2,1,1),(50,17,4))
  for sign in [-1,1]:
   r=2*U+sign*z[:,:,0]
   f,b,t=issue(x,xp,[(np.arange(100),z)],[r],5)
   assert t[0]['theta']==-sign/4 and not b[1].any() and f[1,0,1]==f[1,0,0]!=1
   assert np.all(f>0) and np.all(f[1,:,4]==1)
if __name__=='__main__':unittest.main()
