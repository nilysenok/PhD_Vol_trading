from pre715b import *
import unittest
from test711 import K714
class Order(unittest.TestCase):
 def test_window(self):
  d=np.arange('2014-12-01','2015-03-01',dtype='datetime64[D]')
  ax=[(d,np.ones(len(d))) for i in NAMES]
  for i in range(8):ax[i][1][25]=2.
  for i in range(4):ax[i][1][24]=2.
  x=inputs(ax,d[25:27])
  assert not x[0].any()
  np.testing.assert_equal(x[1,-1,0],[1,1,1,1,0])
  for i,(t,y) in enumerate(ax):y[24:26]=y[24:26][::-1]
  np.testing.assert_equal(inputs(ax,d[[26]])[0,-1,0],[1,1,-1,1,0])
  ax[0][1][0]=np.nan
  z=inputs(ax,d[[26]])[0]
  assert not z[1:].any() and z[0,0,0]
  ax[0]=(np.delete(d,24),np.ones(len(d)-1))
  assert not inputs(ax,d[[26]])[0,1:].any()
 def test_controls(self):
  x=np.array([[1,1,-1,1,-1],[1,1,-1,1,0],[1,1,1,1,1],[1,2,0,0,0]],'i1')
  r=np.array([0.,2.,4.,5.])
  a,p=factors(x,r,x)
  assert (a>0).all() and (a[:3,0]==a[:3,2]).all()
  np.testing.assert_allclose(a[:3,:4].mean(0),a[0,0],atol=1.e-14)
  assert a[0,1]<a[0,0]<a[2,1] and np.isclose(a[:3,4].mean(),1.)
  for u in [x[:0],x]:
   np.testing.assert_equal(factors(u,np.zeros(len(u)),x)[0],1.)
  y=factors(x[:2],r[:2],x)[0]
  np.testing.assert_equal(y[:,1],y[:,0])
  y=factors(x,r*np.array([0.,0.,0.,1.]),x)[0]
  np.testing.assert_equal(y[:,1],y[:,0])
  assert y[0,4]==1 and y[0,3]==y[0,0]
 def test_both(self):
  rng=np.random.default_rng(763)
  for y in (2016,2018):
   d=np.arange('2014-05-01',f'{y+1}-01-01',2,dtype='datetime64[D]')
   d=np.unique(np.r_[d,BAD]);ax=[]
   for i,name in enumerate(NAMES):
    t=d if i else np.delete(d,[140,145]);r=rng.lognormal(0.,.75,len(t));r[::19+i]=0
    if name=='IRAO':r[t==BAD]=np.nan
    ax.append((t,r))
   dates=data(ax);archive={h:np.empty((0,17)) for h in H};rows=[];X=inputs(ax,dates)
   assert not X[(dates>BAD)&(dates<=BAD+np.timedelta64(2,'D')),0].any()
   for j,(ds,v) in enumerate(ax):
    alt=list(ax);alt[j]=(ds,v*0)
    np.testing.assert_equal(inputs(alt,dates)[:,j],X[:,j])
   for period in periods(y):
    c=np.datetime64(period.start_time,'D')
    now=dates[(dates>=c)&(dates<=np.datetime64(period.end_time,'D'))]
    bank=schedule(ax,dates,c,now,archive,X)
    rows.extend(count_rows('fake',str(period),bank));verify(ax,dates,c,now,archive,bank)
    for h in H:
     inp=rng.uniform(.25,1.25,(len(now),17,5));meta=dict(h=h);F=issue(inp,bank,meta,[])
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
