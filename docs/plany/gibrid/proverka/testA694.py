from runA694 import *
from test687 import Trials,unittest
import score694 as s
class Synthetic(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(42)
  self.r=self.rng.exponential(size=(16,17))
  self.r[0]=0;self.r[1,1:]=0
  self.b=proj(self.rng.normal(size=self.r.shape))
 def test_cold_group(self):
  p=shapes();b,g,q=p
  b[:,0,0,1,1]=1.
  w=np.ones((7,17,3,4));w[4]=0.
  x,y,c=actions(w,p)
  for t in (x,y):
   assert not t[:,:,0,:].any() and not t[:,:,2,:].any() and not t[4].any()
   assert t[2,:,1,:].any()
 def test_e_inputs(self):
  p=shapes();b,g,q=p
  b[:,:,:,1,2]=np.arange(17.)
  w=np.ones((7,17,3,4));w[:,:,1,2]=np.linspace(-.001,.001,17)
  x=actions(w,p)[0]
  assert x[:,:,1,0].any()
  for i in [0,6,12]:np.testing.assert_equal(x[:,:,:,i],x[:,:,:,i+2])
 def test_parts(self):
  r=self.r;b=self.b
  t=terms('V',r,b)
  for c in 'SVA':
   p=partition(r,c);rho=p.mean((1,2))/r.mean()
   eq(rho.sum(),1.)
   a,d=[terms('V',u/m,b) for u,m in zip(p,rho)]
   for v,x,y in zip(t,a,d):eq(v,rho[0]*x+rho[1]*y)
   with self.assertRaises(AssertionError):single(c,b,np.zeros_like(r))
   with self.assertRaises(AssertionError):single(c,b,r[:2])
  a=np.zeros((1,17));a[0,0]=17
  assert partition(a,'S')[1].sum()==0 and partition(a,'V')[1].sum()==16
  assert not partition(np.ones_like(a),'A')[1].any()
 def test_gate(self):
  r=self.r
  x=self.rng.normal(size=(len(r),4));x[:,0]=1
  m=partition(r,'V').mean(2)
  u=self.rng.normal(size=4)
  z=self.rng.normal(size=4)
  f,g,Hess=gate_terms(u,x,m)
  assert np.linalg.eigvalsh(Hess).min()>0
  eps=1.e-5
  l=gate_terms(u-z*eps,x,m);a=gate_terms(u+z*eps,x,m)
  np.testing.assert_allclose((a[1]-l[1])/(2*eps),Hess.dot(z),atol=1.e-8)
  np.testing.assert_allclose((a[0]-l[0])/(2*eps),g.dot(z),atol=1.e-8)
  for mode in 'RE':
   g,res=gate(x,m,mode)
   assert res<=1.e-10
   z=expit(np.einsum('ti,i->t',x,g))
   w=m.sum(0);ok=w>0
   if mode=='R':eq(w.dot(z),m[1].sum())
   else:eq(z[ok].mean(),(m[1,ok]/w[ok]).mean())
 def test_caps(self):
  w=np.ones((2,17,3,4))
  p=shapes();b,g,q=p
  b[:,0,0,:,0]=-5;b[:,1,0,:,0]=4;q.fill(.1)
  raw,c,z=actions(w,p)
  assert z[:,:,:,0].all() and abs(c).max()<=np.log(2)+1e-14
  assert abs(raw[0,0,0,0]-raw[0,0,0,1])>.1
  b[:,1]=b[:,0]
  raw,c,z=actions(w,p)
  eq(raw[:,:,:,0],raw[:,:,:,1])
  g.fill(1)
  eq(actions(w,p)[0],raw)
 def test_robust(self):
  n=28;r=self.rng.uniform(.1,2,size=(n,17,3));w=inputs(r+1,self.rng.lognormal(size=r.shape))
  a=fit(r,w)
  b=fit(np.concatenate([r,0*r])[:n],np.concatenate([w,-w])[:n])
  for x,y in zip(a,b):np.testing.assert_equal(x,y)
  assert min(min(t['maximum'],t['raw']) for t in compare_actions(a,w))>1.e-12
  ref=prior.fit(r,w)
  z=np.stack([ref[k][0] for k in CODES])
  for c in OLD:
   np.testing.assert_equal(actions(w,a)[1][:,:,:,CODES.index(c)],prior.actions(w,z)[0][:,:,:,CODES.index(OLD[c])])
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
    sol=fit(r,w[:len(v)][ok])
    beta=sol
    if not ok.any():assert not beta[0].any()
    else:assert min(min(a["raw"],a["maximum"]) for a in compare_actions(sol,w[:len(v)][ok]))>1.e-12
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
