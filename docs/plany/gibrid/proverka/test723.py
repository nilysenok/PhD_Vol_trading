from run723 import *
import unittest
class Crossing(unittest.TestCase):
 def test_equal(self):
  f=np.ones(10)
  for y in (f,np.arange(1.,11)):
   val,band,low,p=decompose(f,f,y)
   assert not band.any() and not val.any() and low.all() and not p['level'] and not p['shape']
  g=f+np.spacing(f)
  assert not decompose(f,g,f)[1].any()
  with self.assertRaises(AssertionError):decompose(f,g,y*0)
 def test_ties(self):
  f=np.ones(4);g=f*2
  a,z=threshold(f,g)
  y=np.array([a[0],z[0],.5*(a[0]+z[0]),2])
  v,b,low,p=decompose(f,g,y)
  np.testing.assert_equal(b,[False,False,True,False])
  assert v[2,0]>0>v[2,3]
  check(v[0,3:],0.);check(v[1,0],0.)
  w=decompose(g,f,y)
  check(v,-w[0]);check(p['level'],-w[-1]['level']);check(p['shape'],-w[-1]['shape'])
 def test_scale(self):
  rng=np.random.default_rng(7)
  f,g,y=rng.uniform(.25,3,(3,101))
  mat,band,low,a=decompose(f,g,y)
  for scale in [1.e-5,10]:
   v,b,k,c=decompose(scale*f,scale*g,scale*y)
   np.testing.assert_equal(band,b);np.testing.assert_equal(low,k)
   check(v[:,:3],mat[:,:3]);check(v[:,3:],mat[:,3:]*scale)
   check(np.array(list(a.values())),np.array(list(c.values())))
  check(decompose(f,1.3*f,y)[-1]['shape'],0.)
 def test_aggregate(self):
  f=np.array([1.,10.]);g=2*f;y=np.array([1.,17.])
  a,b,*_=decompose(f,g,y)
  assert not b.any() and a[:,0].sum()<0 and a[:,3].sum()>0 and a[:,4].sum()>0
 def test_both(self):
  for yr in (2016,2018):
   d=np.arange('2014-06-01',f'{yr+1}-01-01',4,dtype='datetime64[D]')
   d=np.unique(np.r_[d,BAD]);rng=np.random.default_rng(218)
   ax=[]
   for i,name in enumerate(NAMES):
    ds=d if i else np.delete(d,[75,111])
    y=rng.exponential(size=len(ds));y[::41]=0
    if name=='IRAO':y[ds==BAD]=np.nan
    ax.append((ds,y))
   days=d[d>=np.datetime64('2015-01-01')];t=previous(ax,days)
   for ix in [0,20,-1]:
    u=days[ix]
    clipped=[(ds[ds<u],r[ds<u]) for ds,r in ax]
    modified=[(ds,np.where(ds>=u,1.e5,r)) for ds,r in ax]
    for sub in [clipped,modified]:np.testing.assert_equal(previous(sub,days[[ix]]),t[[ix]])
    if ix==20:
     x=targets(clipped,days,1);y=targets(ax,days,1)
     assert (x[0]>0).sum()<(y[0]>0).sum()
     m=~np.isnat(x[1]);np.testing.assert_equal(x[0][m],y[0][m])
   for h in H:
    y,v=targets(ax,days,h);f,g=rng.uniform(.1,2,(2,*y.shape))
    data,profiles=parts({},f,g,y,days,t,v,True)
    assert data[0]['n']==(y>0).sum() and len(profiles)==17
    y[:,1]=0
    with self.assertRaises(AssertionError):parts({},f,g,y,days,t,v,True)
if __name__=='__main__':unittest.main()
