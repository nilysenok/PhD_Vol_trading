"""Independent K579 algebra, scenario, state sharing and chronological guards."""
from decimal import Decimal,localcontext
import numpy as np
import pandas as pd
import pytest
import krug576 as m
import krug575 as prior

def fixture():
 rng=np.random.default_rng(576);y=rng.lognormal(0,1,80);F=rng.lognormal(0,1,80);x=np.arange(80)%2
 y[0]=0.
 return y,F,x

def test_exact_decomposition_and_balance():
 y,F,x=fixture();co=m.moments(y,F,x);a=co[5,'P']
 W=1/F;mu,nu=m.mean(y),m.mean(W)
 A=nu*(y-mu);D=mu*(W-nu);I=(y-mu)*(W-nu)
 np.testing.assert_allclose(mu*nu+A+D+I,y/F,rtol=1e-14,atol=1e-14)
 np.testing.assert_allclose(sum(co[k,'P']['raw'] for k in m.K),co[5,'T']['raw'],atol=1e-14,rtol=1e-14)
 for c in co.values():
  assert abs(np.sum(c['counts']*c['raw']))<1e-12
  assert np.dot(c['counts'],c['values'])/len(y)==pytest.approx(c['mean'],abs=1e-14)
  assert len(c['beta'])==17

def test_previous_balanced_control():
 y,F,x=fixture();co=m.moments(y,F,x);ref=prior.balanced(y/F,x)
 for k in m.K:np.testing.assert_allclose(co[k,'T']['values'],ref['values'],atol=1e-14,rtol=1e-14)

def test_constant_Y_F_and_zero():
 y,F,x=fixture()
 a=m.moments(np.full(len(y),.1),F,x)
 for k in (5,63):assert a[k,'P']['contrast']==0 and np.all(a[k,'P']['raw']==0)
 a=m.moments(y,np.full(len(y),.1),x)
 for k in (22,63):assert a[k,'P']['contrast']==0 and np.all(a[k,'P']['raw']==0)
 a=m.moments(np.zeros(len(y)),F,x)
 for c in a.values():
  np.testing.assert_array_equal(c['values'],[1.,1.]);assert c['mean']==c['mu']==0 and c['lam']==1

def test_absent_contrast():
 y,F,x=fixture();x[:]=1
 for c in m.moments(y,F,x).values():
  assert c['weight']==0 and not c['contrasts'].any() and c['contrast']==0
  np.testing.assert_array_equal(c['values'],[m.mean(y/F)]*2)

def test_interaction_with_equal_group_means():
 # Both groups have the same means of Y and 1/F; their covariance differs.
 y=np.tile([1.,3.,1.,3.],8);W=np.tile([1.,3.,3.,1.],8);x=np.tile([0,0,1,1],8)
 c=m.moments(y,1/W,x)
 assert c[5,'P']['contrasts'][0]==c[5,'P']['contrasts'][1]==0
 assert c[5,'P']['contrasts'][2]==-2 and c[5,'P']['contrasts'][3]==-2

def test_protection_and_units():
 y=np.tile([1e-4,10.,10.,1e-4],12);F=np.tile([1e-4,10.,10.,1e-4],12);x=np.tile([0,0,1,1],12)
 rng=np.random.default_rng(578)
 for _ in range(50):
  y=np.exp(rng.uniform(-8,8,48));F=np.exp(rng.uniform(-8,8,48))
  co=m.moments(y,F,x)
  if any(c['lam']<1 for key,c in co.items() if key[1]=='P'):break
 else:raise AssertionError('protection fixture did not activate')
 scaled=m.moments(y*1e4,F*1e4,x)
 for key,c in co.items():
  assert (c['values']>=c['mean']/2-1e-12).all() if key[1]=='P' else True
  assert c['lam']==1 if key[1]!='P' else 0<c['lam']<=1
  np.testing.assert_allclose(c['values'],scaled[key]['values'],rtol=1e-12,atol=1e-12)

def test_scenario_decimal():
 with localcontext() as ctx:
  ctx.prec=60;r=Decimal('1.2');a=1/r+r.ln()-1;b=r-r.ln()-1
  gain=Decimal('.1')*a-Decimal('.05')*b
  assert abs(a-Decimal('.015654890127287959545051358487849'))<Decimal('1e-32')
  assert abs(gain-Decimal('.000681567'))<Decimal('5e-10')

def test_future_and_maturity(monkeypatch):
 monkeypatch.setattr(m,'H',(1,));monkeypatch.setattr(m,'TICKERS',('a',))
 monkeypatch.setattr(m.origin.earlier,'legacy_fit',lambda p,c:{})
 monkeypatch.setattr(m.origin.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
 d=pd.date_range('2015-02-01',periods=60);y=np.resize([0.,.5,2.,4.],60)
 p=pd.DataFrame(dict(ticker='a',date=d,tp=d+pd.Timedelta(days=1),h=1,B=1.,rv=y,target_jump=np.minimum(.3,y),x5=np.arange(60)%2,x22=0,x63=1,t5=1,t22=0,t63=0,N=4,e=2))
 cut=d[35];query=p[p.date>=cut].copy().reset_index(drop=True);model=m.fit(p,cut)
 assert model[1][1,'a']['n']==34
 expected=m.predict(query,model,True)
 altered=p.copy();altered.loc[altered.tp>=cut,['rv','target_jump','B','x5']]=[1e9,1e9,999,1]
 for history in [p[p.tp<cut].copy(),altered]:
  fit=m.fit(history,cut)
  for key,c in model[1][1,'a']['co'].items():np.testing.assert_array_equal(c['beta'],fit[1][1,'a']['co'][key]['beta'])
  for a,b in zip(expected,m.predict(query,fit,True)):np.testing.assert_array_equal(a,b)
 for a,b in zip(expected,m.predict(query.assign(rv=1e9,tp=pd.Timestamp('2099-01-01'),x22=1,x63=0,t5=0,t22=1,t63=1),model,True)):np.testing.assert_array_equal(a,b)
 missing=query.assign(e=0);P,D,I,T,V,ok=m.predict(missing,model)
 assert not ok.any()
 for a in (P,T,V):np.testing.assert_array_equal(a,np.repeat(I[:,None],3,1))

def test_no_permission_no_io():
 for end in ('2016-12-31','2018-12-31','2019-12-31','2026-03-02'):
  with pytest.raises(AssertionError):m.read_raw(end)
