from releaseC694 import *
from testA694 import Trials,Synthetic,unittest
class Fortran(unittest.TestCase):
 def test_archive(self):
  rng=np.random.default_rng(42)
  for n in (1,7,61):
   u=rng.lognormal(size=(n,17,3));t=rng.lognormal(size=u.shape)
   x=shapes()
   b=rng.normal(size=(21,17,3,4))
   for k,h in OLD.items():
    x[0][CODES.index(k),0]=b[CODES.index(h)]
   y,c=issue(u,t,x)
   z,d=prior.issue(u,t,np.asfortranarray(b.reshape(-1,4)).reshape(b.shape))
   old,mask=two(u,t,x)
   for i,k in enumerate(CODES):
    if k in OLD:
     j=CODES.index(OLD[k])
     np.testing.assert_equal(y[:,:,:,i],z[:,:,:,j])
     np.testing.assert_equal(c[:,:,:,i],d[:,:,:,j])
    else:
     np.testing.assert_equal(y[:,:,:,i],old[:,:,:,i])
     np.testing.assert_equal(c[:,:,:,i],mask[:,:,:,i])
if __name__=='__main__':unittest.main()
