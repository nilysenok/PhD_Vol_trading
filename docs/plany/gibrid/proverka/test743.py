from core743 import *
from test742 import T
import unittest
class End(unittest.TestCase):
 def setUp(self):
  r=np.random.default_rng(746)
  t=np.arange('2014-06-01','2014-10-01',dtype='datetime64[D]')
  i=np.arange(len(t))%17
  x=r.uniform(-.5,.5,(len(t),3));x[:6,2]=np.nan
  E=r.integers(2,size=(len(t),2,23))
  self.data=t,i,t+22,x,E
 def test_swap(self):
  t,i,v,x,E=self.data
  for per in (np.arange(len(t))%3!=0,np.ones(len(t),bool)):
   e=E.copy();e[per,:,-2:]=E[per,:,-2:][:,:,::-1]
   alt=t,i,v,x,e
   for mode in range(2):
    np.testing.assert_equal(centre(self.data,mode),centre(alt,mode))
    for j in range(3):
     assert slope(self.data,mode,j,'T')==slope(alt,mode,j,'T')
     if per.all():assert slope(self.data,mode,j,'J')==-slope(alt,mode,j,'J')!=0
 def test_empty(self):
  blank=tuple(a[:0] for a in self.data)
  assert (centre(blank,0)==.5).all() and slope(blank,0,1,'T')==0.
  t,i,v,x,E=self.data
  short=t,i*0,v,x,E
  assert slope(short,0,1,'J')==0.
  M=E[:,0,-2:].mean()
  assert (centre(short,0)[1:]==M).all()
  assert centre(short,0)[0]==(.5*E[:,0,-2:].sum()+22*M)/(len(t)+22)
 def test_cut(self):
  t,i,v,x,E=self.data
  with self.assertRaises(ValueError):past([(t,i,np.full_like(v,v[-1]),x,E)],v[-1])
 def test_clip(self):
  p=np.array([0.,.25,.25,.5,1.]);x=np.array([[.2,np.nan,1.,-.5,-1.]])
  f,d,c=predict(p,x,1.)
  assert c==3 and d[0,1]==0
  z=stats(np.arange(5),np.arange(5)+1,np.zeros((5,2)),p,f[0],d[0])
  assert z['gain']==-z['same']==-z['cost']<0
 def test_prefix(self):
  ds=np.arange('2014-01-01','2014-05-01',dtype='datetime64[D]')
  r=np.random.default_rng(7);ax=[(ds,r.uniform(size=len(ds))) for i in NAMES]
  s=ds[-22:]
  p=centre(self.data,1);z=slope(self.data,1,2,'T')
  X=predictors(morning(ax,s))
  f=predict(p,X[:,:,2],z)[0]
  for k in (0,-1):
   cut=s[k]
   for alt in [[(d[d<cut],u[d<cut]) for d,u in ax],[(d,np.where(d<cut,u,0.)) for d,u in ax]]:
    Y=predictors(morning(alt,s[[k]]))
    np.testing.assert_equal(predict(p,Y[:,:,2],z)[0],f[[k]])
if __name__=='__main__':unittest.main()
