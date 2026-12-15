from core691 import *
from core687 import labels
import unittest
def toy():
 ds=np.busday_offset(np.datetime64('2015-01-01'),np.arange(780))
 return ds,[np.delete(ds,59+i) for i in range(17)],np.random.default_rng(998).uniform(1,2,(len(ds),17,3))
class Synthetic(unittest.TestCase):
 def test_branch(self):
  d,cal,f=toy()
  for y in (2016,2018):
   old=None
   for v in range(4*(y-2015)+1):
    cut=np.datetime64('2015-01','M')+3*v
    cut=cut.astype('datetime64[D]')
    a=invert(d,cal,cut,f)
    b=invert(d[d<cut],[z[z<cut] for z in cal],cut,f[d<cut])
    g=f.copy();g[d>=cut]=np.nan
    c=invert(d,cal,cut,g)
    for result in (b,c):
     assert result[0]==a[0]
     for x,z in zip(a[1:],result[1:]):np.testing.assert_equal(x,z)
    if old:
     for x,z in zip(old[1:4],a[1:4]):np.testing.assert_equal(x,z[:len(x)])
    old=a
    info,t,idx,F,Q=a
    assert (t<cut).all() and info['active']==bool(v)
    lab=labels(d,cal,cut)
    np.testing.assert_equal(~np.isnat(lab),Q>=0)
    np.testing.assert_equal(lab[Q>=0],d[Q[Q>=0]])
    if v>=2:assert info['mixed'] and info['cross']
    if not v:continue
    for use in [np.ones(len(t),bool)]+([t.astype('datetime64[Y]')==np.datetime64(str(y0),'Y') for y0 in range(2015,y)] if v==4*(y-2015) else []):
     Y=np.ones(F[use].shape[:2]);Y[0,0]=0
     energy,parts=analyse(Y,F[use])
     for x,z in parts.values():
      for name in range(18):
       ix=slice(name,name+1) if name<17 else slice(None)
       obs=stats(x[:,ix],z[:,ix])
       assert obs['pos']+obs['neg']<=1.00000000001
 def test_duplicated(self):
  d,cal,f=toy();cal[1][2]=cal[1][1]
  with self.assertRaises(AssertionError):invert(d,cal,d[-1],f)
 def test_gap(self):
  d,cal,f=toy();C=d[55]
  a,t,i,F,Q=invert(d,cal,C,f)
  assert Q[d.searchsorted(BAD)-1,3,0]==-1
  assert Q[d.searchsorted(BAD),3,0]==d.searchsorted(BAD)+1
  assert Q[-1,0,0]==-1 and t[-1]<C
 def test_cos(self):
  x=np.ones((5,17))
  assert stats(x,x)['lo']==1 and stats(x,-x)['hi']==-1
  z=np.zeros_like(x);z[-1,2]=1
  assert stats(z,x)['peak']==1 and np.isnan(stats(z*0,x)['cos'])
  f=np.ones((5,17,3))
  u,h=analyse(x+z,f)
  assert abs(u['commonE']-1/17)<1.e-12 and stats(*h['S'])['xy']==0
  f[:,:,1]=2
  u,h=analyse(x,f)
  assert stats(*h['V'])['cos']==-1.
  np.testing.assert_equal(h['A'][0],analyse(x+z,f)[1]['A'][0])
if __name__=='__main__':unittest.main()
