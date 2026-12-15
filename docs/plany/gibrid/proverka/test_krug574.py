"""Independent K577 synthetic moments, thresholds, causality and probability."""
import numpy as np
import pandas as pd
import pytest
import krug574 as m

def test_balanced_normal_equations():
 z=np.array([1.,2.,3.,5.,8.,12.,16.]);x=np.array([0,0,1,1,1,1,1])
 mean,v,n,w=m.balanced(z,x)
 assert np.sum(n*v)==pytest.approx(z.sum(),abs=1e-14)
 A=np.diag(n.astype(float))+22*np.array([[1.,-1.],[-1.,1.]])
 b=np.array([z[x==i].sum() for i in range(2)])
 np.testing.assert_allclose(v,np.linalg.solve(A,b),rtol=1e-14,atol=1e-14)
 assert w==10/(10+22*7)

def test_missing_group_and_empty_event():
 z=np.arange(4,dtype=float);x=np.ones(4,int)
 mean,v,n,w=m.balanced(z,x);assert mean==1.5 and w==0
 np.testing.assert_array_equal(v,[1.5,1.5])
 mean,v,n,w=m.balanced(z,x,np.zeros(4,bool));assert mean==w==0
 np.testing.assert_array_equal(v,[0,0])

def data():
 y=np.r_[np.ones(16),np.full(20,5.),np.full(4,10.)]
 x=np.tile([0,1],20);F=np.full(40,2.);B=np.full(40,5.)
 return y,F,B,x

def test_threshold_and_strict_boundary():
 y,F,B,x=data();co=m.moments(y,F,B,x)
 for k in m.K:
  a=co[k,'P'];assert a['U']==5 and a['q']==.1
  assert list(a['events'])==[2,2]
  assert a['beta'][0]==5 and co[k,'T']['beta'][0]==0
  np.testing.assert_array_equal(a['values'],co[k,'T']['values'])
  np.testing.assert_array_equal(co[k,'V']['values'],m.balanced(y/F,x)[1])
  assert len(a['beta'])==17

def test_all_zero_and_empirical_zero_threshold():
 y,F,B,x=data();B=np.linspace(1,3,len(y))
 for Y in [np.zeros(len(y)),np.r_[np.zeros(39),1.]]:
  co=m.moments(Y,F,B,x)
  for k in m.K:
   assert co[k,'P']['U']==np.median(B)
   for name in 'PVT':assert (co[k,name]['values']>0).all()
  if not np.any(Y):
   for c in co.values():np.testing.assert_array_equal(c['values'],[1.,1.])

def test_constant_state_no_artificial_contrast():
 y,F,B,x=data();x[:]=1;R=np.mean(y/F)
 for c in m.moments(y,F,B,x).values():
  np.testing.assert_allclose(c['values'],R,atol=1e-15,rtol=1e-15)
  assert c['contrast']==0.

def test_body_and_severity_differentiation():
 y,F,B,x=data();base=m.moments(y,F,B,x)
 body=y.copy();body[0]=1.5;body[1]=.5
 b=m.moments(body,F,B,x)
 for k in (5,22):np.testing.assert_array_equal(base[k,'P']['values'],b[k,'P']['values'])
 assert not np.array_equal(base[63,'P']['values'],b[63,'P']['values'])
 severity=y.copy();severity[-4]=11.;severity[-3]=9.
 b=m.moments(severity,F,B,x)
 for k in (5,63):np.testing.assert_array_equal(base[k,'P']['values'],b[k,'P']['values'])
 assert not np.array_equal(base[22,'P']['values'],b[22,'P']['values'])

def test_single_event_single_state_and_no_exceedance():
 y,F,B,x=data();y[:]=1.;y[-1]=10.
 co=m.moments(y,F,B,x)
 assert co[5,'P']['q']==1/40
 # One event class gives both severity estimates exactly their common mean.
 assert co[22,'P']['contrast']==0.
 co=m.moments(np.ones(40),F,B,x)
 for k in m.K:
  assert co[k,'P']['e']==0 and co[k,'P']['q']==0
  np.testing.assert_array_equal(co[k,'P']['values'],[.5,.5])

def test_probability_and_units():
 y,F,B,x=data();a=m.moments(y,F,B,x);b=m.moments(y*100,F*100,B*100,x)
 for key,c in a.items():
  np.testing.assert_allclose(c['values'],b[key]['values'],rtol=1e-14,atol=1e-14)
  assert ((c['p']>=0)&(c['p']<=1)).all()
 high=y>a[5,'P']['U'];prob=a[5,'P']['p'][x]
 assert np.mean((prob-high)**2)<=np.mean((a[5,'P']['q']-high)**2)+1e-15

@pytest.mark.parametrize('bad',[np.nan,np.inf,-1.])
def test_invalid_target_stops(bad):
 y,F,B,x=data();y[0]=bad
 with pytest.raises(AssertionError):m.moments(y,F,B,x)

def frame():
 dates=pd.date_range('2015-02-01',periods=60);y=np.resize([0.,.5,2.,4.],60)
 return pd.DataFrame(dict(ticker='a',date=dates,tp=dates+pd.Timedelta(days=1),h=1,B=1.,rv=y,target_jump=np.minimum(.3,y),x5=np.arange(60)%2,x22=np.arange(60)%2,x63=np.arange(60)%2,window_B=1.))

def test_maturity_and_mutation(monkeypatch):
 monkeypatch.setattr(m,'H',(1,));monkeypatch.setattr(m,'TICKERS',('a',))
 monkeypatch.setattr(m.origin.earlier,'legacy_fit',lambda p,c:{})
 monkeypatch.setattr(m.origin.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
 p=frame();cut=p.date.iloc[35];query=p[p.date>=cut].copy().reset_index(drop=True)
 model=m.fit(p,cut);expected=m.predict(query,model,True)
 assert model[1][1,'a']['n']==34
 altered=p.copy();altered.loc[altered.tp>=cut,['rv','target_jump','B','x5']]=[1e9,1e9,999,1]
 for history in [p[p.tp<cut].copy(),altered]:
  fit=m.fit(history,cut)
  for k in m.K:
   for name in 'PVT':np.testing.assert_array_equal(model[1][1,'a']['co'][k,name]['beta'],fit[1][1,'a']['co'][k,name]['beta'])
  for a,b in zip(expected,m.predict(query,fit,True)):np.testing.assert_array_equal(a,b)
 for a,b in zip(expected,m.predict(query.assign(rv=1e9,tp=pd.Timestamp('2099-01-01')),model,True)):np.testing.assert_array_equal(a,b)
 assert expected[5].all()

def test_cold_and_distinct_hypotheses(monkeypatch):
 monkeypatch.setattr(m,'H',(1,));monkeypatch.setattr(m,'TICKERS',('a',))
 monkeypatch.setattr(m.origin.earlier,'legacy_fit',lambda p,c:{})
 monkeypatch.setattr(m.origin.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
 p=frame();cold=m.fit(p,p.tp.iloc[20]);assert not cold[1]
 assert (m.predict(p,cold)[0]==1).all()
 model=m.fit(p,p.tp.iloc[-1]);a=m.predict(p,model)
 # Only breadth is the state: other 573 signals never enter the 574 forecast.
 b=m.predict(p.assign(x22=1-p.x22,x63=1-p.x63),model)
 for u,v in zip(a,b):np.testing.assert_array_equal(u,v)

def test_no_permission_no_io():
 for end in ('2016-12-31','2018-12-31','2019-12-31','2026-03-02'):
  with pytest.raises(AssertionError):m.read_raw(end)
