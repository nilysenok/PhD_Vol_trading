from run698 import *
from test687 import Trials,unittest
from test693 import Synthetic as Historical
import score698 as s
class Synthetic(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(42)
  self.r=self.rng.exponential(size=(32,17))
  self.x=self.rng.normal(size=self.r.shape)
 def test_zeros(self):
  r=self.r.copy();r[0]=0;r[:,1]=0
  for g,M in local(r*0,self.x):assert not g.any() and not M.any()
  for g,M in local(r[:1],self.x[:1]):assert not g.any() and not M.any()
  for g,M in local(r[1:2],self.x[1:2]):eq(g,np.zeros_like(g));eq(M,np.zeros_like(M))
  for g,M in local(r,self.x)[:2]:eq(M[1],np.zeros(17))
 def test_pair(self):
  x=self.x;r=self.r
  for (g,H0),(a,M) in zip(local(r,x),local(r,x+np.arange(17))):
   eq(g,a);eq(H0,M)
  for n in (2,32):
   for (g,H0),(a,M) in zip(local(r[:n],x[:n]),local(r[:n][::-1],x[:n][::-1])):
    eq(g,a);eq(H0,M)
  g,M=local(r,x)[2]
  def dual(b):
   h=b[None,:]*x
   return (((r[:-1]+r[1:])*np.logaddexp(h[:-1],h[1:])-r[:-1]*h[:-1]-r[1:]*h[1:]).sum()/34)
  u=self.rng.normal(size=17);e=1.e-4
  self.assertAlmostEqual((dual(-e*u)-dual(e*u))/(2*e),g.dot(u),7)
  self.assertAlmostEqual((dual(-e*u)+dual(e*u)-2*dual(0*u))/e**2,np.einsum('ij,i,j',M,u,u),5)
 def test_schur(self):
  r=self.r.copy();r[0]=0;r[:,2]=0
  x=self.x
  i,j=np.indices(r.shape)
  X=x.reshape(-1,1)*np.eye(17)[j.ravel()]
  for k,(g,B) in enumerate(local(r,x)[:2]):
   design=np.eye(17)[j.ravel()]
   w=np.broadcast_to(r.mean(0),r.shape)
   if k:
    design=np.column_stack([design,np.eye(len(r))[i.ravel()]])
    w=w*r.mean(1)[:,None]/r.mean()
   weights=np.sqrt(w.reshape(-1,1))
   A=weights*design;Y=weights*X
   Z=Y-np.einsum('ij,jk->ik',A,np.linalg.lstsq(A,Y,rcond=None)[0])
   eq(B,np.einsum('ij,ik->jk',Z,Z)/17)
   eq(g,np.einsum('ij,i->j',X,(r-w).ravel())/17)
 def test_caps(self):
  w=np.ones((2,17,3,4))
  b=np.zeros((21,17,3,4));b[:,1,0,0]=10
  w[:,:,0,3]=np.arange(17)
  a,c=actions(w,b)
  assert c.all() and abs(a).max()<=np.log(2)+1e-14
  eq(a.sum(1),np.zeros((2,3,21)))
 def test_prefix(self):
  t=np.arange('2015-03-01','2015-05-01',dtype='datetime64[D]')
  v=np.broadcast_to(t[:,None,None]+np.array(H),(len(t),17,3))
  r=self.rng.exponential(size=v.shape)
  f=self.rng.lognormal(size=r.shape);p=self.rng.lognormal(size=f.shape)
  w=inputs(f,p)
  k=v.max((1,2))<t[50]
  pre=fit_new(r[k],w[k],t[k],v[k])[0]
  r[~k]=0;f[~k]*=30
  post=fit_new(r[k],inputs(f,p)[k],t[k],v[k])[0]
  for code in CODES:np.testing.assert_equal(pre[code][0],post[code][0])
  for a in compare_actions(pre,w[k]):
   assert a['maximum']>1.e-12
   if a['control'][-1] in 'GDCJ':assert a['db']>1.e-12
 def test_both(self):
  days=pd.bdate_range('2015-01-01','2018-12-31').to_numpy(dtype='datetime64[D]')
  cal=[np.delete(days,80+2*i) for i in range(17)]
  rng=np.random.default_rng(445)
  F=rng.lognormal(size=(len(days),17,3));T=rng.lognormal(size=F.shape)
  w=inputs(F,T)
  axes=[(ds,(np.arange(len(ds))%23)/11) for ds in cal]
  s.ledger=[];s.groups=[];s.dec=[];s.splits=[];s.terms=[]
  for y in (2016,2018):
   for cut in [*pd.period_range('2015Q1',str(y-1)+'Q4',freq='Q'),pd.Period(y,freq='Y')]:
    start=cut.start_time.to_datetime64();end=cut.end_time.to_datetime64()
    meta=dict(branch='synthetic'+str(y),block=str(cut))
    row,v,ok=support(days,cal,start,w)
    r=outcomes(axes,v[ok],F[:len(v)][ok])
    short=[(d[d<start],a[d<start]) for d,a in axes]
    np.testing.assert_equal(r,outcomes(short,v[ok],F[:len(v)][ok]))
    sol,hist=fit_new(r,w[:len(v)][ok],days[:len(v)][ok],v[ok])
    beta=np.stack([sol[c][0] for c in CODES])
    if not ok.any():assert not beta.any()
    else:assert min(a["maximum"] for a in compare_actions(sol,w[:len(v)][ok]))>1.e-12
    here=(days>=start)&(days<=end)
    f,_=issue(F[here],T[here],beta)
    if not here.any():continue
    for j in (0,-1):
     p=F[here][j][None];q=T[here][j][None]
     np.testing.assert_equal(issue(p,q,beta)[0][0],f[j])
    sub=pd.concat([pd.DataFrame(dict(ticker=name,date=d,rv=a)) for name,(d,a) in zip(NAMES,axes)])
    sub=sub[sub.date.between(cut.start_time,cut.end_time)]
    sub.loc[(sub.ticker=='IRAO')&(sub.date==pd.Timestamp(BAD)),'rv']=0
    ds=days[here]
    for j,h in enumerate(H):
     base=np.tile(F[here,:,j,None],(1,1,5))
     prices=np.concatenate([base,f[:,:,j]],2)
     if not ok.any():assert (f[:,:,j]==base[:,:,:1]).all()
     y0=s.split(meta,ds,sub,axes,None,prices,h)
     s.score(dict(**meta,h=h),y0,prices,np.zeros_like(y0),ds)
  s.decisions()
  assert len(s.dec)==18 and len(s.ledger)==1404
if __name__=='__main__':unittest.main()
