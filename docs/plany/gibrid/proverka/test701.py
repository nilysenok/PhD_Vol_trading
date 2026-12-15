from run701 import *
from test687 import Trials,unittest
import score701 as s
class Synthetic(unittest.TestCase):
 def setUp(self):
  self.rng=np.random.default_rng(42)
 def test_profile(self):
  days=np.arange('2014-01-01','2016-01-01',dtype='datetime64[D]')
  cut=np.datetime64('2015-03-01')
  cal=[np.delete(days,50+i) for i in range(17)]
  data=[(ds,self.rng.lognormal(size=len(ds))) for ds in cal]
  data[0][1][18]=0
  cropped=[(d[d<cut],r[d<cut]) for d,r in data]
  base=descriptors(data,cut)
  np.testing.assert_equal(base[:2],descriptors(cropped,cut)[:2])
  assert base[2][0]['nphi']==len(cropped[0][0])-3
  assert base[2][3]['nphi']==len(cropped[3][0])-3
  for d,r in data:r[d>=cut]*=7
  assert descriptors(data,cut)[2]==base[2]
  with self.assertRaises(AssertionError):descriptors(data,np.datetime64('2014-03-01'))
  with self.assertRaises(AssertionError):descriptors([(days,np.ones(len(days)))]*17,cut)
 def test_graph(self):
  v=np.exp(self.rng.normal(size=17)*.2)*.25
  x=np.outer(v,v);np.fill_diagonal(x,0.)
  eq(entropy(x.sum(1)),x)
  for W in networks(np.ones(17),np.ones(17)).values():eq(W,E)
  eq(lap(E),P0*17/16)
 def test_solution(self):
  g=self.rng.normal(size=17)
  H0=np.diag(abs(g))
  systems=networks(self.rng.normal(size=17),self.rng.normal(size=17))
  b0=g.sum()/(22+H0.sum())
  d={}
  for k,w in systems.items():
   z,row=terms701(g,H0,w,1,k)
   M=H0+22*(EYE+lap(w))
   X=np.block([[M,np.ones((17,1))],[np.ones((1,17)),np.zeros((1,1))]])
   v=np.linalg.solve(X,np.r_[g-H0.sum(1)*b0,0.])[:-1]
   eq(z,b0+v);d[k]=v
  for key in systems:
   L=lap(systems[key])-lap(systems['SR'])
   assert np.linalg.norm(d[key]-d['SR'])<=np.linalg.norm(L,2)*np.linalg.norm(d['SR'])+1e-10
   eq(mul(P0,mul(H0,d[key]-d['SR']))+22*mul(EYE+lap(systems[key]),d[key]-d['SR']),-22*mul(L,d['SR']))
 def test_equal(self):
  with self.assertRaises(AssertionError):
   list(compare_actions({code:(np.zeros((17,3,4)),0,0) for code in CODES},np.ones((2,17,3,4))))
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
 def test_both(self):
  days=pd.bdate_range('2015-01-01','2018-12-31').to_numpy(dtype='datetime64[D]')
  cal=[np.delete(days,80+2*i) for i in range(17)]
  rng=np.random.default_rng(445)
  F=rng.lognormal(size=(len(days),17,3));T=rng.lognormal(size=F.shape)
  w=inputs(F,T)
  axes=[(ds,(np.arange(len(ds))%23)/11) for ds in cal]
  pre=np.arange('2014-01-01','2015-01-01',dtype='datetime64[D]')
  profile_axes=[(np.r_[pre,d],np.r_[rng.lognormal(size=len(pre)),a]) for d,a in axes]
  s.ledger=[];s.groups=[];s.dec=[];s.splits=[];s.terms=[]
  for y in (2016,2018):
   for cut in [*pd.period_range('2015Q1',str(y-1)+'Q4',freq='Q'),pd.Period(y,freq='Y')]:
    start=cut.start_time.to_datetime64();end=cut.end_time.to_datetime64()
    meta=dict(branch='synthetic'+str(y),block=str(cut))
    row,v,ok=support(days,cal,start,w)
    r=outcomes(axes,v[ok],F[:len(v)][ok])
    short=[(d[d<start],a[d<start]) for d,a in axes]
    np.testing.assert_equal(r,outcomes(short,v[ok],F[:len(v)][ok]))
    args=r,w[:len(v)][ok],days[:len(v)][ok],v[ok]
    sol,_,net,prof=fit701(*args,profile_axes,start)
    if len(r):
     changed=[(d,np.where(d<start,y,45.)) for d,y in profile_axes]
     short=[(d[d<start],a[d<start]) for d,a in profile_axes]
     assert descriptors(short,start)[2]==descriptors(changed,start)[2]==prof
    before=old699.fit_new(*args)[0]
    beta=np.stack([sol[c][0] for c in CODES])
    if not ok.any():assert not beta.any()
    else:assert min(a["maximum"] for a in compare_actions(sol,w[:len(v)][ok]))>1.e-12
    here=(days>=start)&(days<=end)
    f,_=issue(F[here],T[here],beta)
    earlier=old699.issue(F[here],T[here],np.stack([before[code][0] for code in CODES]))[0]
    for code,parent in REPLAY.items():np.testing.assert_equal(f[...,CODES.index(code)],earlier[...,CODES.index(parent)])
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
