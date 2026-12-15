from test783 import Test
from pre784 import *
from core784 import fit,cap,P17,noise
import unittest
def brute(u,x,r,t,h):
 rows=[(a,b) for a in range(len(t)) for b in range(a+1,len(t)) if t[b]-t[a]!=h+1]
 a,b=np.array(rows).T;w=u[a]*u[b];w*=sum(u)/(2*sum(w))
 m=(22+(u[:,None]*r).sum(0))/(22+sum(u))
 dx=x[a]-x[b];y=(r[a]-r[b])/m;y-=y.mean(1)[:,None]
 H=np.einsum('ij,ik,i->jk',dx,dx,w)*P17;g=(w[:,None]*dx*y).sum(0)
 l=H.sum(1)
 B=np.block([[H+np.eye(17)*22,l[:,None]],[l[None],np.zeros((1,1))]])
 return np.linalg.solve(B,np.r_[-g,0])[:-1]
class New(unittest.TestCase):
 def test_limit(self):
  ones=np.ones(17)
  assert cap(.25,ones,-ones)==0
  assert abs(cap(.1,-ones,ones*3)-.05)<1e-14
 def test_matrix(self):
  gen=np.random.default_rng(7)
  x=gen.uniform(-1,1,(27,17));r=gen.uniform(.2,2,x.shape)
  t=np.delete(np.arange(30),[2,16,19]);h=5
  z=graph([(t,x[:,:,None])],h);i,j=z[1:3]
  assert len(i)>0
  S,d,v,M,dd,H=fit(x,r,t,h,i,j,(22+r.sum(0))/49)
  assert S['T']>0 and S['q']>0
  np.testing.assert_allclose(d,brute(np.ones(len(t)),x,r,t,h),rtol=0,atol=1e-13)
  delta=np.zeros(len(t));delta[2]=1e-5;delta[13]=-1e-5
  direct=(brute(1+delta,x,r,t,h)-brute(1-delta,x,r,t,h))/2e-5
  np.testing.assert_allclose(dd[2]-dd[13],direct,rtol=0,atol=1e-10)
  K=np.maximum(0,1-abs(t[:,None]-t)/(h+2))
  R=dd-dd.mean(0)
  np.testing.assert_allclose(np.einsum('ij,ia,jb->ab',K,R,R),noise(t,h,dd),atol=1e-15)
  S,d,v,*_=fit(x,1+x*.5,t,h,i,j,np.ones(17))
  assert max(abs(d))<1e-14 and S['q']==0 and not v.any() and S['N']>0
  S,d,v,M,dd,H=fit(x*0,r,t,h,i,j,(22+r.sum(0))/49)
  assert not d.any() and not dd.any() and not H.any() and S['N']==0
 def test_no_cache(self):
  x=np.arange(340,dtype='<i8').reshape(4,17,5)
  a=digest(x);raw=x.tobytes()
  assert a==digest(np.frombuffer(raw,'<i8').reshape(4,17,5))
  assert a!=digest(np.frombuffer(raw[:-1]+b'!', '<i8'))
  assert a!=digest(x[:-1])
if __name__=='__main__':unittest.main()
