from run688 import *
from test687 import Trials,toy,unittest
import score688 as s
class Cases(unittest.TestCase):
 def setUp(self):
  self.r=np.random.default_rng(59).exponential(size=(3,17,3))
  self.r[0,1]=0
  self.w=inputs(1.+self.r,2.-np.tanh(self.r))
  self.k={k:(A,d) for k,A,d in systems(self.r,self.w)}
 def test_edges(self):
  w=self.w.reshape(3,51,4)
  for ch,P in networks().items():
   left,right=np.nonzero(np.triu(P,1))
   for key in [ch+k for k in 'RLE'] if ch in 'SVA' else [ch]:
    M=np.zeros((204,204));b=np.zeros(204)
    for t,r in enumerate(self.r.reshape(3,51)):
     for i in range(51):
      v=np.zeros(204);v[4*i:4*i+4]=w[t,i]
      b+=v*(r[i]-1)/34
      M+=np.outer(v,v)*(1+r[i])/68
     for i,j in zip(left,right):
      ix=np.r_[4*i:4*i+4,4*j:4*j+4]
      v=np.r_[w[t,i],-w[t,j]]
      if not key.endswith('E'):b[ix]+=v*P[i,j]*(r[i]-r[j])/34
      M[np.ix_(ix,ix)]+=np.outer(v,v)*P[i,j]*(2 if key.endswith('L') else r[i]+r[j])/68
    eq(M,self.k[key][0]);eq(b,self.k[key][1])
 def test_derivative(self):
  U=self.k['U']
  for name,P in networks().items():
   A,d=self.k[name+'R' if name in 'SVA' else name]
   rr=np.einsum('ij,tj->ti',np.eye(51)-P,self.r.reshape(3,51))
   eq((d-U[1])*34,dot(rr,self.w.reshape(3,51,4)))
   shift=np.tile([1.,0,0,0],51)
   eq(np.einsum('ij,j->i',A-U[0],shift),np.zeros(204))
   eq((d-U[1]).dot(shift),0.)
  for a,b,c in zip(self.k['SR'],self.k['VR'],self.k['J']):eq(.5*(a+b),c)
 def test_profile(self):
  for key in ['VR','AL','C']:
   A,d=self.k[key]
   b,t,_=normal(key,A,d)
   full=np.block([[A+22*np.eye(204),-22*B],[-22*B.T,396*np.eye(12)]])
   v=solve(full,np.r_[d,np.zeros(12)],assume_a='pos')
   eq(v,np.r_[b.ravel(),t.ravel()])
 def test_unit(self):
  r=np.ones_like(self.r)
  for k,A,d in systems(r,self.w):
   eq(d,np.zeros_like(d))
   if k in ['SR','VR','AR','J','K']:eq(A.diagonal()[::4],np.full(51,len(r)/17))
 def test_caps(self):
  x=np.ones((3,17,3));b=np.zeros((1,17,3,4))
  b[0,:,:,0]=[-10.,0.,10.]
  f,c=issue(x,x,b);eq(f[0,0,:,0],np.array([.5,1.,2.]))
  assert c.sum()==102
 def test_null(self):
  for key,(b,t,err) in fit(self.r[:0],self.w[:0]).items():assert not np.any(b) and not np.any(t) and err==0
 def test_spaces(self):
  sol=fit(self.r,self.w)
  for k in 'SVA':
   assert not sol[k+'D'][1].any()
   eq(sol[k+'G'][0],np.tile(sol[k+'G'][1],(17,1,1)))
  assert min(distinguish(sol).values())>1e-12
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
  assert len(s.dec)==18 and len(s.ledger)==1296
if __name__=='__main__':unittest.main()
