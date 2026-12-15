from run695 import *
from test687 import Trials,unittest
import score695 as s
class Synthetic(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(42)
  self.t=np.arange('2015-03-01','2015-04-30',dtype='datetime64[D]')
  self.v=np.broadcast_to(self.t[:,None,None]+np.array(H),(len(self.t),17,3))
  self.r=self.rng.exponential(size=self.v.shape);self.r[0]=0
 def test_inverse(self):
  x=self.rng.normal(size=(4,17,17));c=np.einsum('tni,tmi->tnm',x,x)+np.eye(17)
  c[0]=2*np.eye(17);c[1]=np.eye(17)+np.outer(np.arange(17),np.arange(17))
  q,u=operators(c)
  v=operators(c,np.einsum('ij,jk->ik',BASIS,np.linalg.qr(x[2,:16,:16])[0]))[1]
  p=self.rng.permutation(17)
  z=operators(c[:,p][:,:,p])[1]
  for a,b,w in zip(u,v,z):
   eq(a,b);eq(a[:,p][:,:,p],w);eq(a[0],.5*CENT)
  for y,w in zip(u[1:],[np.eye(17)*c,c]):
   j=np.linalg.solve(w,np.tile(np.eye(17),(len(w),1,1)))
   o=j.sum(1)
   t=j-o[:,:,None]*o[:,None,:]/o.sum(1)[:,None,None]
   eq(y,t*(16*q/np.trace(t,axis1=1,axis2=2))[:,None,None])
 def test_windows(self):
  t,v,r=self.t,self.v,self.r
  links,history=signals(t,v,r)
  assert history[22*3]['k']==0 and history[23*3]['k']==1 and history[-1]['k']==22
  assert history[23*3]['M']==22/23
  for i in [3,23,41,57]:
   q=r.copy();q[i:]*=30
   assert signals(t,v,q)[1][:3*(i+1)]==history[:3*(i+1)]
   for j,h in enumerate(H):
    ids=np.flatnonzero((v<t[i]).all((1,2)))[-22:]
    assert len(ids)==history[3*i+j]['k']
    y=r[ids,:,j].mean(1)
    eq(links[j][0][i],(22+y.sum())/(22+len(y)))
  with self.assertRaises(AssertionError):fit_new(r[:22],np.ones((22,17,3,4)),t[:22],v[:22])
 def test_direct(self):
  t,v,r=self.t,self.v,self.r
  w=self.rng.normal(size=(*r.shape,4));w[:,:,:,0]=1.
  sol,_=fit_new(r,w,t,v)
  a,Q,e=signals(t,v,r)[0][0]
  for code in CODES:
   if code in OLD:continue
   b,theta,res=sol[code]
   z=b[:,0];h=theta[0]
   idx='SVA'.index(code[0])-int(code.endswith('E'))
   q=Q[idx] if idx>=0 else np.tile(CENT,(len(t),1,1))
   x=w[:,:,0].copy()
   if code.endswith('C'):x[:,:,1:]=0
   u=np.ones_like(a) if code.endswith('L') else a
   y=proj((z*x).sum(2))
   g=(x*(u[:,None]*np.einsum('tin,tn->ti',q,u[:,None]*y-e))[:,:,None]).sum(0)/17
   if code.endswith('G'):eq(g.sum(0)+22*h,np.zeros(4))
   else:eq(g+22*(z-h),np.zeros_like(z))
  assert len(list(compare_actions(sol,w)))==24
  q=r.copy();q[46:]*=8
  z,_=fit_new(q[:46],w[:46],t[:46],v[:46])
  g,_=fit_new(r[:46],w[:46],t[:46],v[:46])
  for k in CODES:np.testing.assert_equal(z[k][0],g[k][0])
 def test_caps(self):
  w=np.ones((2,17,3,4))
  b=np.zeros((21,17,3,4));b[:,1,0,0]=10
  a,c=actions(w,b)
  assert c.all() and abs(a).max()<=np.log(2)+1e-14
  eq(a.sum(1),np.zeros((2,3,21)))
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
