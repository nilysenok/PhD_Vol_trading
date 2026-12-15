from run699 import *
from test687 import Trials,unittest
import score699 as s
class Synthetic(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(42)
  self.r=self.rng.exponential(size=(32,17,3))
 def test_pen(self):
  z=self.rng.normal(size=17);u=z.sum()/18
  eq((z-u).dot(z-u)+u*u,((z-z.mean())**2).sum()+17*z.mean()**2/18)
 def test_kkt(self):
  g=self.rng.normal(size=17)
  for H0 in [np.diag(abs(g)),np.eye(17),np.zeros((17,17)),np.outer(g,g)]:
   out,rows=solvers(g,H0)
   c=rows['A']['b0']
   matrix=H0+22*(np.eye(17)-1/17+1/289)
   for ch in 'SVA':
    X=np.ones((1,17))
    if ch=='A' and rows['A']['unorm']>1.e-12:X=np.vstack([X,H0.sum(1)])
    k=len(X)
    A=np.block([[matrix,X.T],[X,np.zeros((k,k))]])
    sol=np.linalg.solve(A,np.r_[g,c*X.sum(axis=1)]) if ch!='S' else np.linalg.solve(matrix,g)
    eq(out[ch],sol[:17])
   if rows['A']['unorm']<=1.e-12:np.testing.assert_equal(out['A'],out['V'])
 def test_rotate(self):
  k=len(self.r);t=np.arange(np.datetime64('2015-03-15'),np.datetime64('2015-04-16'))
  w=inputs(1+self.r,1+self.r**2)
  sol,h=fit_new(self.r,w,t,None)
  before=old.fit_new(self.r,w,t,None)[0]
  stack=lambda a:np.stack([a[key][0] for key in CODES])
  y=actions(w,stack(sol))[0];ref=old.actions(w,stack(before))[0]
  for alias,code in REPLAY.items():np.testing.assert_equal(y[...,CODES.index(alias)],ref[...,CODES.index(code)])
  for c in 'SVA':
   b=sol[c+'R'][0]
   eq(sol[c+'C'][0][:,:,0],np.roll(b[:,:,0],1,axis=0))
   eq(sol[c+'C'][0][:,:,1],b[:,:,1])
  assert len(list(compare_actions(sol,w)))==27
  sol['VR']=sol['SR']
  with self.assertRaises(AssertionError):list(compare_actions(sol,w))
  w[:]=0;w[:,:,1,2]=np.arange(17)*50000.
  a,f=actions(w,np.stack([sol[c][0] for c in CODES]))
  assert f.any() and abs(a).max()<=np.log(2)+1.e-12
 def test_accept(self):
  for n,m,threshold,ok in [(3,9,2.e-10,True),(2,9,2.e-10,False),(3,8,2.e-10,False),(3,9,1.e-10,False)]:
   s.ledger=[];s.groups=[];s.splits=[];s.dec=[]
   for j,block in enumerate(['Q1','Q2','Q3','Q4','2016']):
    tag=dict(branch='synthetic',h=22,block=block)
    for code in RULES:
     victory=(j<n or j==4) and code=='SR'
     s.ledger.append(dict(**tag,rule=code,loss=-threshold if victory else 0.))
     if code in ('SR','VR','AR'):s.splits.append(dict(**tag,parent='XP',signal=code,gain=threshold if victory else 0.))
     if j==4:
      for i in range(17):s.groups.append(dict(**tag,axis='ticker',key=str(i),rule=code,dq=-threshold/m if i<m and victory else 0.))
   s.decisions();assert s.dec[0]['passed']==ok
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
   if a['control'] not in ['U','K']:assert a['db']>1.e-12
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
