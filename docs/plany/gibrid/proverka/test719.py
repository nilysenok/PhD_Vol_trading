from pre719 import *
from test718 import K721,K714
import unittest
class K722(unittest.TestCase):
 def test_equal_activity(self):
  x=np.array([0,1,1,0])
  votes=np.array([[1]*16,[2]*16,[2]*16,[1]*16])
  zz=[np.stack([(t==j).mean(1) for j in range(5)],1) for t in [votes,np.repeat(votes,2,axis=1)]]
  for r in (np.array([0.,2.,4.,0.]),np.array([0.,1.e10,2.,4.])):
   f,stats=factors(x,zz[0],r)
   np.testing.assert_equal(f,factors(x,zz[1],r)[0])
   np.testing.assert_equal(f[:,0],1.)
   np.testing.assert_allclose(f[:,1],f[:,3],atol=1e-14)
   assert f[0,1]<f[0,2]<1<f[1,2]<f[1,1]
   assert stats[0]['K']==2
 def test_empty(self):
  x=np.zeros(4,dtype=int);z=np.zeros((4,5));z[:,1]=1.
  for n in (0,4):np.testing.assert_equal(factors(x[:n],z[:n],np.zeros(n))[0],1.)
  f,s=factors(x,z,np.array([0.,2.,4.,6.]))
  np.testing.assert_equal(f[:,:4],1.)
  np.testing.assert_equal(f[2],1.);np.testing.assert_equal(f[:2,4:],3.)
  assert s[0]['eta']==s[1]['nx']==0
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
