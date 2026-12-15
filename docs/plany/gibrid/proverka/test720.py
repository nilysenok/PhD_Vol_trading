from run720 import *
import unittest
class Shape(unittest.TestCase):
 def test_limit(self):
  F=np.ones((17,3));B=np.zeros((17,2))
  f,z,_=day(F,B,empty())
  assert f[:,0].all() and not f[:,1:].any() and not z.any()
  F[:,2]=.75
  f,z,_=day(F,B,empty())
  assert (z[:,0]>0).all() and not z[:,2].any()
  F[:,1]=.9;F[:,2]=.3
  f,z,_=day(F,B,empty())
  assert f[:,3].all() and f[:,5].all() and (z[:,0]>0).all()
  np.testing.assert_allclose(z[:,2],0,atol=1.e-14)
  F[:,1]=1-1.e-11
  assert not day(F,B,empty())[0][:,3].any()
  for a in [0,-1,np.inf,np.nan]:
   F[0,0]=a
   with self.assertRaises(AssertionError):day(F,B,empty())
 def test_peer(self):
  F=np.ones((17,3));B=np.zeros((17,2));F[0]=[1,.9,.7]
  assert not day(F,B,empty())[0][:,3].any()
  F[1]=[1,.9,.8]
  f,z,p=day(F,B,empty())
  assert f[:,3].sum()==2 and not f[:,5].any()
  np.testing.assert_allclose(z[:2,2],[1/15,-1/15])
  np.testing.assert_equal(z[:2,8:],1.)
  F[1,2]=1.2
  f,z,_=day(F,B,p)
  assert f[0,5] and not f[1,5] and f[:,4].sum()==2
  np.testing.assert_allclose(z[0,2],.2/1.6)
  np.testing.assert_allclose(z[0,7],1/15)
 def test_anchors(self):
  F=np.ones((17,3));B=np.ones((17,2));B[:,1]=0
  F[:4]=[[2,1.9,.9],[.25,.4,1.4],[2,1.,1.4],[1.5,.9,1.]]
  f,z,_=day(F,B,empty())
  np.testing.assert_equal(f[:4,1],[1,-1,1,0])
  assert z[0,1]>0 and z[1,1]<0 and z[2,1]==0 and not z[:,6].any()
  rng=np.random.default_rng(42)
  for _ in range(10):
   G=rng.uniform(.25,10.,(17,3));B=rng.uniform(.5,4.,(17,2));a=rng.uniform(.1,2.,(17,1))
   order=rng.permutation(17)
   f,z,_=day(G,B,empty());v,w,_=day((G*a)[order],(B*a)[order],empty())
   np.testing.assert_equal(v,f[order]);np.testing.assert_allclose(w,z[order],atol=1e-12,rtol=0.)
 def test_centres(self):
  d=np.arange('2014-11-01','2015-03-11',dtype='datetime64[D]')
  y=np.arange(len(d),dtype=float)*1.e-12
  ax=[(d,y)]*17;ix=NAMES.index('IRAO')
  b=y.copy();b[d==BAD]=np.nan;ax[ix]=(d,b)
  B=centres(ax,d)
  assert B[22,0,0]==21/2.e12 and B[44,0,1]==B[22,0,0]
  assert (B[d==BAD,ix]>0).all()
  assert B[d.searchsorted(BAD)+1,ix,0]==0 and B[d.searchsorted(BAD)+23,ix,1]==0
  assert not centres([(d,y*0)]*17,d).any()
 def test_full(self):
  rng=np.random.default_rng(1)
  for year in (2016,2018):
   d=np.arange('2014-01-01',f'{year+1}-01-01',5,dtype='datetime64[D]')
   ax=[]
   for i in range(17):
    t=d if i else np.delete(d,[93])
    ax.append((t,rng.uniform(1e-7,1e-3,len(t))))
   data=[]
   for period in periods(year):
    start=np.datetime64(period.start_time,'D')
    s=d[(d>=start)&(d<=np.datetime64(period.end_time,'D'))]
    f=replay(ax,s,start,np.ones((2,17))*.1)
    u=s[len(s)//2];other=[(t,np.where(t>=u,1.,y)) for t,y in ax]
    g=replay(other,s,start,np.ones((2,17))*.1)
    np.testing.assert_equal(g[s<=u],f[s<=u])
    np.testing.assert_equal(centres(other,s[s<=u]),centres(ax,s[s<=u]))
    data.append((str(period),s,f))
   out=rowdata(ax,data,'synthetic')
   assert len(out['gate'])==3
   panel=out['panel']
   assert not panel.peer0.iloc[:17].any()
if __name__=='__main__':unittest.main()
