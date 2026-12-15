from run692 import *
from test691 import Synthetic,unittest
import score692 as s
from scipy.linalg import solve
class Trial(unittest.TestCase):
 def test_fit(self):
  rng=np.random.default_rng(692)
  w=(rng.normal(size=(28,17,8)),rng.normal(size=(28,17,8)),np.arange(28))
  r=rng.exponential(size=(28,17,3))
  z=fit(r,w)
  for code,(a,t,_) in z.items():
   x=design(w,code)
   u=block_diag(*x.transpose(1,0,2))
   y=(r-1).transpose(1,0,2).reshape(-1,3)
   if code.endswith('G'):
    u=x.transpose(1,0,2).reshape(-1,4)
    B=374*np.eye(4)
   else:
    B=374*np.kron(np.eye(17)-(0 if code.endswith('D') else 1/18),np.eye(4))
   beta=solve(np.einsum('ij,ik->jk',u,u)+B,np.einsum('ij,ih->jh',u,y))
   eq(a,beta.reshape(-1,4,3).transpose(0,2,1)+np.zeros_like(a))
  assert len(list(compare_actions(z,w)))==24
  for c in 'SVA':
   for k in [c+j for j in 'LEGDC']+list('UKJ'):
    with self.assertRaises(AssertionError):list(compare_actions({**z,k:z[c+'R']},w))
  with self.assertRaises(AssertionError):fit(r,(w[0],w[1],np.zeros(28)))
 def test_move(self):
  f=np.ones((2,17,3));f[:,0,1]=2;f[1,0,0]=3
  y=np.ones((2,17));y[0,0]=0
  z=factors(f,y)
  eq(z[:,0,4],np.array([.25,-.25]));eq(z[:,0,5],np.array([.25,.25]))
  assert z[0,0,2]==0 and z[0,1,2]==-1/17 and z[0,0,3]==-.5
  w=(z,z[::-1],np.array([1,2]))
  np.testing.assert_equal(design(w,'VE'),design((z[::-1],z,w[2]),'VR'))
  assert not design(w,'AC')[:,:,1:3].any()
 def test_issue(self):
  b=np.zeros((21,17,3,4));b[:,:,:,0]=[-.6,1.,2.]
  x=np.ones((1,17,3))
  z=np.zeros((1,17,8))
  f,c=issue(x,(z,z,[]),b)
  eq(f[0,0,:,0],np.array([.5,2.,2.]))
  np.testing.assert_equal(c[0,0,:,0],[True,False,True])
 def test_both(self):
  days=pd.bdate_range('2015-01-01','2018-12-31').to_numpy(dtype='datetime64[D]')
  cal=[np.delete(days,80+2*i) for i in range(17)]
  rng=np.random.default_rng(445)
  F=rng.lognormal(size=(len(days),17,3))
  axes=[(ds,(np.arange(len(ds))%23)/11) for ds in cal]
  s.ledger=[];s.groups=[];s.dec=[];s.splits=[];s.terms=[]
  for y in (2016,2018):
   w=past(days,axes,F,days[-1],days)
   for cut in [*pd.period_range('2015Q1',str(y-1)+'Q4',freq='Q'),pd.Period(y,freq='Y')]:
    start=cut.start_time.to_datetime64();end=cut.end_time.to_datetime64()
    meta=dict(branch='synthetic'+str(y),block=str(cut))
    v=labels(days,cal,start)
    ok=~np.isnat(v).any((1,2))
    r=outcomes(axes,v[ok],F[:len(v)][ok])
    short=trim(axes,start)
    np.testing.assert_equal(r,outcomes(short,v[ok],F[:len(v)][ok]))
    ww=physical(days,axes,F,start,days[days<start],take(w,days<start))
    train=take(ww,ok)
    sol=fit(r,train)
    beta=np.stack([sol[c][0] for c in CODES])
    if not ok.any():assert not beta.any()
    else:assert len(list(compare_actions(sol,train)))==24
    here=(days>=start)&(days<=end)
    f,_=issue(F[here],take(w,here),beta)
    for j in (0,-1):
     d=days[here][j]
     q=physical(days,axes,F,d,np.array([d]),take(w,days==d))
     np.testing.assert_equal(issue(F[here][j][None],q,beta)[0][0],f[j])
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
