from run689 import *
from test688 import Trials,Cases,unittest
import score689 as s
class New(unittest.TestCase):
 def test_criterion(self):
  rng=np.random.default_rng(692)
  r=rng.exponential(size=(4,17,3));r[:,0,0]=0
  W=inputs(r+1,2+1/(r+1));b=rng.normal(size=204)
  D=np.einsum('tihj,ihj->tih',W,b.reshape(17,3,4))
  for code,A,d in projected(r,W):
   key=code[0];proj=restrict(D,key)
   eq(proj,restrict(D+3,key));assert abs(proj).max()>0
   val=((1-r)*proj/2+(1+r)*proj**2/8).sum()
   if not code.endswith('L'):
    G=networks()[key]
    i,j=np.nonzero(np.triu(G,1))
    v=proj.reshape(4,51);q=r.reshape(4,51)
    z=v[:,i]-v[:,j]
    val+=np.sum(G[i,j]*((q[:,j]-q[:,i])*z/2+(q[:,j]+q[:,i])*z*z/8))
   eq(np.einsum('i,ij,j',b,A,b)*.5-d.dot(b),val/17)
  eq(restrict(np.ones_like(D),'A'),np.zeros_like(D))
  z=np.arange(17)[:,None]*np.arange(3)[None,:]
  assert np.max(abs(restrict(z[None],'A')))>0
 def test_radial(self):
  xp=np.ones((2,17,3));b=np.zeros((21,17,3,4));b[:,0,1,0]=5.
  f,c=issue(xp,xp,b)
  for k,key in enumerate(CODES):
   if key.endswith('C') or key=='U':assert c[:,:,:,k].sum()==2
   else:
    assert c[:,:,:,k].all()
    z=np.log(f[:,:,:,k]);eq(z,restrict(z,key[0]))
  t=xp.copy();t[0,0,0]=np.nan
  with self.assertRaises(AssertionError):issue(xp,t,b)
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
