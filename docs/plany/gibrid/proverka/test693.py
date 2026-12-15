from run693 import *
from test687 import Trials,unittest
import score693 as s
class Synthetic(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(42)
  self.r=self.rng.exponential(size=(6,17))
  self.r[0]=0;self.r[1,1:]=0
  self.b=self.rng.normal(size=self.r.shape)
 def test_criteria(self):
  r=self.r;b=self.b;dx=self.rng.normal(size=r.shape);eps=1.e-5
  for k in 'SVAUKJ':
   v,g,Hess=terms(k,r,b)
   assert np.linalg.eigvalsh(Hess).min()>-1.e-12
   if k!='U':eq(v,terms(k,r,b+1.9)[0])
   if k in 'SKVAJ':
    eq(v[0],0.);eq(Hess[0],np.zeros((17,17)))
    eq(terms(k,r*6,b)[0],v*(1 if k in 'SK' else 6))
   l=terms(k,r,b-eps*dx);h=terms(k,r,b+eps*dx)
   np.testing.assert_allclose((h[0]-l[0])/(2*eps),(g*dx).sum(1),rtol=1.e-8,atol=1.e-8)
   np.testing.assert_allclose((h[1]-l[1])/(2*eps),np.einsum('tij,tj->ti',Hess,dx),rtol=1.e-8,atol=1.e-8)
  m=r+1.
  for k in 'VA':eq(terms(k,m,proj(np.log(m)))[1],np.zeros_like(r))
  y=np.array([[1.,1.],[9.,1.]])
  x=np.tile(np.log(y.mean(0)),(2,1))
  assert abs(terms('S',y,x)[1].mean(0)[0])>.05
 def test_pairs(self):
  V,G,M=terms('A',self.r,self.b)
  for i,(r,b) in enumerate(zip(self.r,self.b)):
   m=(r*np.exp(-b/2)).mean();p=np.exp(b/2).mean()
   eq(V[i],2*(m*p-r.mean()))
   u=r*np.exp(-b/2)/17;v=np.exp(b/2)/17
   eq(G[i],v*m-u*p)
   eq(M[i],.5*(np.diag(v*m+u*p)-np.outer(v,u)-np.outer(u,v)))
   z=proj(self.b)[i]
   B=terms('A',self.r,np.zeros_like(self.b))[2][i]
   eq(z.dot(B.dot(z)),((r+r.mean())*z*z).mean()/2)
 def test_systems(self):
  r=self.r;w=self.rng.normal(size=(len(r),17,4))
  for k in CODES:
   x=design(w,k)
   b,t,e=solve_one(k,w,r)
   if k.endswith('C'):assert not b[:,1:].any()
   if k.endswith('E'):assert not b[:,2:].any()
   z=self.rng.normal(size=(4 if k.endswith('G') else 68))*.01
   d=self.rng.normal(size=len(z));eps=1.e-6
   v,g,M=eval_at(k,x,r,z)
   l=eval_at(k,x,r,z-eps*d);u=eval_at(k,x,r,z+eps*d)
   assert np.linalg.eigvalsh(M).min()>1.
   eq((u[0]-l[0])/(2*eps),g.dot(d))
   eq((u[1]-l[1])/(2*eps),M.dot(d))
 def test_caps(self):
  w=np.ones((2,17,3,4))
  b=np.zeros((21,17,3,4));b[:,1,0,0]=10
  a,c=actions(w,b)
  assert c.all() and abs(a).max()<=np.log(2)+1e-14
  eq(a.sum(1),np.zeros((2,3,21)))
  r=np.zeros((3,17,3))
  z=fit(r,np.ones((*r.shape,4)))
  assert all(t['db']==t['maximum']==0 for t in compare_actions(z,np.ones((*r.shape,4))))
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
    beta=np.stack([sol[c][0] for c in CODES])
    if not ok.any():assert not beta.any()
    else:assert min(min(a["db"],a["maximum"]) for a in compare_actions(sol,w[:len(v)][ok]))>1.e-12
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
