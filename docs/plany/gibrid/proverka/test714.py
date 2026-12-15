from core714 import *
from test711 import K714
import unittest
class K717(unittest.TestCase):
 def test_windows(self):
  d=np.arange('2014-08-01','2015-02-01',dtype='datetime64[D]')
  ax=[(d,np.arange(len(d))*1.e-12) for _ in NAMES]
  s=d[[22,23,44,45]]
  _,_,m,w,X=snapshot(ax,s)
  np.testing.assert_equal(m[:,:,0],[[-1,-1],[21,-1],[63,-1],[65,21]])
  ax[2][1][:22]=np.nan
  z=snapshot(ax,s)[2]
  assert z[3,1,2]<0 and z[3,0,2]==65
  ax[3][1][22:44]=0
  z=snapshot(ax,s)[2]
  assert z[3,1,3]==21 and z[3,0,3]==0
 def test_geometry(self):
  d=np.arange('2014-01-01','2015-02-01',dtype='datetime64[D]')
  ax=[(d,np.ones(len(d))) for _ in NAMES]
  ax[0]=(d[:-3],np.ones(len(d)-3))
  _,_,m,w,X=snapshot(ax,d[-1:])
  z,_=geometry(m,w)
  assert z[0,0,2]==0 and z[0,1,2]==2
  for i in range(17):
   a,b=[set(np.delete(w[0,k],i,axis=0).ravel()) for k in (0,1)]
   assert len(a&b)==z[0,i,2]
  assert not geometry(m*0,w)[0].any()
 def test_identity(self):
  rng=np.random.default_rng(59)
  for n in (1,9,65,338):
   y=rng.integers(0,2,(n,4))
   z=moments(y)
   np.testing.assert_allclose(z['gap'],np.mean((y[:,0]-y[:,1]-(y[:,0]-y[:,1]).mean())*(y[:,2]-y[:,3]))/2,atol=1.e-15)
  assert moments(np.zeros((22,4)))['g11']==0
  assert describe4(np.full((6,4),2))['gap'] is None
  z=describe4(np.array([[0,1,0,2],[1,2,1,0],[1,1,1,1],[2,0,0,1]]))
  assert (z['n11'],z['n22'],z['n'],z['f15'])==(3,2,1,1)
 def test_both(self):
  for y in (2016,2018):
   d=np.arange('2014-06-01',f'{y+1}-01-01',3,dtype='datetime64[D]')
   d=np.unique(np.r_[d,BAD]);rng=np.random.default_rng(3)
   ax=[]
   for i,name in enumerate(NAMES):
    t=d if i!=0 else np.delete(d,[95,96])
    v=rng.exponential(size=len(t));v[::17]=0
    if name=='IRAO':v[t==BAD]=np.nan
    ax.append((t,v))
   tables=run(ax,y,'fake')
   assert len(tables['gate'])==9
   change=[(t,np.where(t>=d[83],42.,v)) for t,v in ax]
   for j in (2,4):np.testing.assert_equal(snapshot(ax,d[46:84])[j],snapshot(change,d[46:84])[j])
if __name__=='__main__':unittest.main()
