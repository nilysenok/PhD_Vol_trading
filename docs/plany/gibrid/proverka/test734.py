from core734 import *
from core728 import prior
import score734 as S
import unittest
from test732 import T
class End(unittest.TestCase):
 def setUp(self):
  self.ds=ds=np.arange('2014-10-01','2015-03-01',dtype='datetime64[D]')
  self.s=ds[-66:]
  rg=np.random.default_rng(77)
  self.p=np.exp(.1*rg.normal(size=(len(ds),17,51)))
  self.p[-13,0,9]=np.nan
  self.p[-53,0,9]=np.nan;self.p[-54,1]=1.
  self.p[-14,8:]=np.nan
  self.p[-6,0]=2.
  self.p[ds==np.datetime64('2015-01-20')]=np.nan
  self.axis=[]
  for i,t in enumerate(NAMES):
   y=rg.uniform(size=len(ds));y[-5]=0.
   if i==3:y[ds==np.datetime64('2015-01-20')]=np.nan
   self.axis.append((ds,y))
  self.args=np.full(17,.003),np.full(17,.1),np.full(17,22)
 def test_derive(self):
  s=self.s;ds=self.ds
  z=prior(self.axis,s,*self.args)
  m,c=derive(ds,self.p,self.axis,s)
  assert not m[0][-13].any() and m[0][-4].all()
  assert m[0][-5,0] and m[4][-5,0,0]==0
  assert m[2][-12,0]==0 and m[2][-11,0]==30
  for j,h in enumerate(H):
   x=features(m,z,z[0][:,:,j],h)
   y,v,ok=target(self.axis,s,m[0],h)
   assert not ok[-h:].any()
   idx,i=np.nonzero(ok)
   mem=[(s[idx],i,v[ok],y[ok]/z[0][:,:,j][ok],x[ok])]
   sol=projection(mem)
   assert set(a['rank'] for a in sol[-1])=={0,11}
   g=issue(x,z[0][:,:,j],m[0],sol)[0]
   assert (g>0).all()
   for k in (0,-1,25):
    cut=s[k]
    for p,d,ax in [(self.p[ds<cut],ds[ds<cut],[(d[d<cut],r[d<cut]) for d,r in self.axis]),(np.where((ds<cut)[:,None,None],self.p,5.),ds,[(d,np.where(d<cut,r,100.)) for d,r in self.axis])]:
     mm,_=derive(d,p,ax,s[[k]])
     zz=prior(ax,s[[k]],*self.args)
     xx=features(mm,zz,zz[0][:,:,j],h)
     np.testing.assert_equal(xx,x[[k]])
     np.testing.assert_equal(issue(xx,zz[0][:,:,j],mm[0],sol)[0],g[[k]])
 def test_rank(self):
  x=np.ones((40,17));s=self.s[:40]
  model=projection([(s,np.zeros(40,int),s+1,np.ones(40),x)])
  assert not any(t['identified'] or t['rank'] for t in model[-1])
 def test_names(self):
  s=self.s;rg=np.random.default_rng(9)
  df=S.pd.DataFrame([(name,d,r) for name,(ds,y) in zip(NAMES,self.axis) for d,r in zip(ds,y) if d>=s[0]],columns=['ticker','date','rv'])
  S.splits=[];S.terms=[];S.dsum=[]
  S.split(dict(branch='full',block='2015Q1'),s,df,self.axis,None,rg.uniform(.3,.5,(len(s),17,15)),5)
  assert [r['signal'] for r in S.terms]==['DR','PR','MR']
  assert len(S.splits)==12
 def test_flip(self):
  r=np.random.default_rng(16)
  a=r.normal(size=(3,2,2))
  src=(a,a*a,a**3)
  z=contrast(*src)
  for t in (tuple(x[:,::-1] for x in src),tuple(x[:,:,::-1] for x in src)):
   np.testing.assert_equal(contrast(*t)[:,6:],z[:,6:])
  t=tuple(np.stack((x[:,0],x[:,1,::-1]),1) for x in src)
  f=contrast(*t)
  np.testing.assert_equal(f[:,6:8],-z[:,6:8])
  np.testing.assert_equal(f[:,8:],z[:,9:7:-1])
 def test_calendar(self):
  days=self.ds[:4]
  p=np.ones((4,17,51));p[0,9:]=np.nan;p[1,8]=np.nan
  p[2,0]=np.nan
  ax=[(days,np.ones(4)) for i in range(17)]
  ax[0]=(days[[0,1,3]],np.ones(3))
  m,c=derive(days,p,ax,days)
  assert not c[:3].any() and not c[-1,0].any()
  assert c[-1,1,0]==(2**17-1-1-2-256)
  assert not m[0].any() and not m[4].any()
if __name__=='__main__':unittest.main()
