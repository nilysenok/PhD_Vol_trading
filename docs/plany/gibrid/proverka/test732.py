from core732 import *
from itertools import permutations
import unittest
def close(a,b):
 np.testing.assert_allclose(a,b,atol=2.e-14,rtol=0.)
class T(unittest.TestCase):
 def test_noise(self):
  err=np.array(list(product([-1.,1.],repeat=6)))
  x=np.diff(err,axis=1)[:,[0,1,3,4]]
  close(metrics(x)[0].mean(),1.)
  shock=np.array([1.,-1.,0.,0.])
  close(metrics(shock)[0],.5)
  close(metrics(x[err[:,1]==err[:,0]])[0].mean(),.5)
  assert metrics(shock)[1]>.0
  close(metrics(np.diff([0.,1.,0.,0.,0.,0.])[[0,1,3,4]])[1],metrics(shock)[1])
 def test_signs(self):
  signs=np.array(list(product([-1.,1.],repeat=8)))
  y=signs*np.array([1.,2.,3.,5.,4.,5.,0.,3.])
  a=y.reshape(-1,2,4)
  U,n,l,q,bg,soft=center(a)
  close(n.mean(0),0.);close(soft.prod(1).mean(),0.)
  raw=np.maximum(n,0.)
  close((raw-bg).prod(1).mean(),0.)
  close((np.maximum(-n,0.)-bg).prod(1).mean(),0.)
  assert not np.allclose((raw-bg).prod(1),raw.prod(1)-bg.prod(1))
  close(metrics(np.array(list(permutations(a[0,0]))))[1].mean(),0.)
  close(metrics(np.array([[1.,1.,-1.,-1.],[1.,-1.,1.,-1.]]))[1],[-1.,.5])
 def test_masks(self):
  p=np.ones((4,17,51))
  p[1,9:]=np.nan;p[2,8:]=np.nan;p[3,0,10]=np.nan
  ids,counts,v,f=calc(p)
  assert ids[1,2,0]==511-4 and not ids[2].any() and not ids[3,0,10]
  assert np.isnan(v[2]).all() and np.all(v[0]==0.)
  assert (counts[1,0]==[46,40,40,80,80]).all()
  a=np.ones((2,8,4));a[1,:4]=-1
  close(peer(a,8)[0],[1.,-1/7])
 def test_path(self):
  ds=np.arange('2015-01-16','2015-01-25',dtype='datetime64[D]')
  t=(ds[:,None]+np.arange(600,1101,10)*np.timedelta64(1,'m')).ravel()
  r=np.random.default_rng(23)
  px=np.stack([grid(ds,t,np.exp(r.normal(size=t.size))) for _ in NAMES],axis=1)
  assert np.isnan(px[ds==BAD]).all()
  for ts,c in [(t[::-1],np.ones(t.shape)),(t+np.timedelta64(1,'m'),np.ones(t.shape)),(t,np.zeros(t.shape))]:
   with self.assertRaises(AssertionError):grid(ds,ts,c)
  own=[ds]*17;own[0]=np.delete(ds,2);px[2,0]=np.nan
  z=inquire(ds,px,own,ds[1:])
  assert not z[1][4].any() and z[0][2,0]==ds[1]
  assert not (z[1][2,1]&1).any()
  for k,d in enumerate(ds[1:]):
   use=ds<d
   for cal,p in [(ds[use],px[use]),(ds,np.where(use[:,None,None],px,200.))]:
    w=inquire(cal,p,[o[o<d] for o in own],np.array([d]))
    for a,b in zip(w,z):np.testing.assert_equal(a,b[[k]])
if __name__=='__main__':unittest.main()
