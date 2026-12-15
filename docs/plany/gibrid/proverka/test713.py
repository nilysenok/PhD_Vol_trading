from pre713 import *
from test711 import K714
import unittest
class K716(unittest.TestCase):
 def test_cells(self):
  x=np.array([0,0,1,1]);z=np.array([0,1,0,1])
  for r in (np.array([0.,4.,4.,1.e10]),np.array([1.,2.,3.,4.]),np.array([1.,2.,1.,2.])):
   f,p=factors(x,z,r)
   np.testing.assert_equal(f[:2,2],1.)
   if r.max()<=4:np.testing.assert_equal(f[:,1],1.)
   if r[0]==r[2]:np.testing.assert_equal(f[:2,3],f[:2,2])
   else:assert f[0,3]<1<f[1,3]
 def test_limits(self):
  z=np.zeros(4,dtype=int);r=np.array([4.,1.,2.,8.])
  for x in (z,np.array([0,0,1,1])):
   f,s=factors(x,z,r)
   np.testing.assert_equal(f[:,:3],1.)
   np.testing.assert_equal(f[2],1.)
   assert s[0]['u0']==1 and s[0]['u1']==1
   if x.any():assert f[0,3]<1<f[1,3]
   else:np.testing.assert_equal(f[:2,3],1.)
   for a in (0,4):np.testing.assert_equal(factors(x[:a],z[:a],np.zeros(a))[0],1.)
 def test_pure(self):
  x=np.array([0,0,1,1]);z=x.copy()
  f,rows=factors(x,z,np.array([0.,2.,4.,7.]))
  np.testing.assert_allclose(f[:2,2],f[:2,3],atol=1.e-14)
  np.testing.assert_allclose(f[:2,4],f[:2,5],atol=1.e-14)
 def test_both(self):
  rng=np.random.default_rng(116)
  for y in (2016,2018):
   d=np.arange('2014-06-01',f'{y+1}-01-01',2,dtype='datetime64[D]')
   d=np.unique(np.r_[d,BAD])
   ax=[]
   for i,name in enumerate(NAMES):
    t=d if i else np.delete(d,[150,189])
    v=rng.exponential(size=len(t));v[::59]=0
    if name=='IRAO':v[t==BAD]=np.nan
    ax.append((t,v))
   dates=data(ax);archive={h:np.empty((0,17)) for h in H};rows=[]
   for period in periods(y):
    c=np.datetime64(period.start_time,'D')
    now=dates[(dates>=c)&(dates<=np.datetime64(period.end_time,'D'))]
    bank=schedule(ax,dates,c,now,archive)
    rows.extend(count_rows('fake',str(period),bank))
    verify(ax,dates,c,now,archive,bank)
    for h in H:
     inp=rng.uniform(.25,1.25,(len(now),17,5))
     meta=dict(h=h);F=issue(inp,bank,meta,[])
     np.testing.assert_equal(F[:,:,:5],inp)
     assert F.shape[-1]==23 and (F>0).all()
     if str(period)=='2015Q1':np.testing.assert_equal(F[:,:,5:],np.repeat(inp[:,:,[1]],18,axis=-1))
     for j in (0,-1):
      t=now[j];modified=[(d,np.where(d>=t,123.,v)) for d,v in ax]
      cropped=schedule(modified,dates,c,now[[j]],archive)
      np.testing.assert_equal(issue(inp[[j]],cropped,meta,[]),F[[j]])
    for h in H:archive[h]=np.concatenate([archive[h],rng.uniform(.1,2,(len(now),17))])
   assert len(gate(rows))==9
if __name__=='__main__':unittest.main()
