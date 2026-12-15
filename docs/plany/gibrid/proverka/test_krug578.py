"""Independent K581 exact nulls, phase coordinates and no future information."""
from fractions import Fraction
from itertools import combinations
import numpy as np
import pandas as pd
import pytest
import krug578 as m
import krug575 as prior

def test_exact_phase_nulls():
 # Exhaustive placements within each small phase, retaining its marginals.
 for n in range(1,6):
  for d in range(n+1):
   D=np.array([1]*d+[0]*(n-d))
   for a in range(n+1):
    overlaps=[]
    for selected in combinations(range(n),a):
     A=np.zeros(n,int);A[list(selected)]=1;overlaps.append(int(D@A))
    assert Fraction(sum(overlaps),len(overlaps))==Fraction(d*a,n)
 # The same argument applies conditionally to the update stratum.

def random_case(rng):
 valid=rng.random(50)>.25;C=rng.integers(0,2,50);B=rng.integers(0,2,50);A=rng.integers(0,2,50)
 update=B.astype(bool)|(rng.random(50)<.3)
 return C,B,A,update,valid

def test_fraction_three_rules():
 rng=np.random.default_rng(581)
 for _ in range(150):
  C,B,A,update,valid=random_case(rng);x,N,e=m.phase(C,B,A,update,valid);D=C*B
  if np.isnan(x).all():continue
  def covariance(mask):
   n=int(mask.sum());d=int(D[mask].sum());a=int(A[mask].sum());z=int((D*A)[mask].sum())
   return Fraction(z,n)-Fraction(d*a,n*n) if n else Fraction(0)
  early=valid&(np.arange(50)<25);late=valid&(np.arange(50)>=25)
  residual=covariance(early)*int(early.sum())+covariance(late)*int(late.sum())
  np.testing.assert_array_equal(x[:3],[residual>0,covariance(late)>covariance(early),covariance(valid&update)>0])
  old,_=prior.states(C,B,A,valid)
  np.testing.assert_array_equal(x[3:],np.repeat(old[0],3))

def test_between_phase_without_within_effect():
 valid=np.ones(50,bool);C=np.ones(50,int);B=np.r_[np.zeros(25,int),np.ones(25,int)];A=B.copy()
 x,_,_=m.phase(C,B,A,np.ones(50,bool),valid)
 assert list(x)==[0,0,1,1,1,1]

def test_negative_covariance_can_increase():
 C=np.ones(50,int);B=np.tile([0,1],25);A=1-B;valid=np.zeros(50,bool);valid[[0,1,2,3,25,26]]=1
 A[25:27]=0
 x,_,_=m.phase(C,B,A,np.ones(50,bool),valid)
 assert x[0]==0 and x[1]==1

def test_boundary_and_single_interval_covariance():
 valid=np.zeros(50,bool);valid[24:26]=1
 C=B=A=np.ones(50,int)
 x,N,e=m.phase(C,B,A,np.ones(50,bool),valid)
 assert N==2 and e==1 and np.all(x==0)
 valid[:]=False;valid[25:27]=True
 assert np.isnan(m.phase(C,B,A,np.ones(50,bool),valid)[0]).all()
 valid[:]=False;valid[[24,26]]=True
 assert np.isnan(m.phase(C,B,A,np.ones(50,bool),valid)[0]).all()

def test_swap_halves():
 rng=np.random.default_rng(582)
 for _ in range(100):
  C,B,A,update,valid=random_case(rng);x,_,_=m.phase(C,B,A,update,valid)
  indices=np.r_[25:50,0:25];z,_,_=m.phase(C[indices],B[indices],A[indices],update[indices],valid[indices])
  if np.isnan(x).any() or np.isnan(z).any():continue
  assert x[0]==z[0] and x[2]==z[2] and np.array_equal(x[3:],z[3:])
  # Strict late-minus-early changes sign; exact zero yields both zero.
  assert not (x[1] and z[1])

def test_equal_debt_and_missing_prices():
 rng=np.random.default_rng(583)
 C=np.exp(rng.normal(0,.01,(3,51)).cumsum(1));Q=np.ones_like(C);A=1/C
 x=m.market_features([C,Q,A]);assert np.isfinite(x).all() and np.all(x[:,:6]==0)
 Q=np.exp(rng.normal(0,.01,(3,51)).cumsum(1));Q[:,25]=np.nan
 x=m.market_features([C,Q,A]);assert np.all(x[:,6]==48) and np.all(x[:,7]==46)
 np.testing.assert_array_equal(x,m.market_features([C*100,Q*100,A*100]))
 Q[:,:26]=np.nan
 assert np.isnan(m.market_features([C,Q,A])[:,:6]).all()

def test_order_and_duplicates():
 raw=pd.DataFrame(dict(begin=['2016-01-05 10:00','2016-01-05 10:10']))
 m.validate_order(raw)
 for frame in [raw.iloc[::-1],pd.concat([raw,raw.iloc[:1]])]:
  with pytest.raises(AssertionError):m.validate_order(frame)

def test_maturity_and_shared_controls(monkeypatch):
 monkeypatch.setattr(m,'H',(1,));monkeypatch.setattr(m,'TICKERS',('a',))
 monkeypatch.setattr(m.origin.earlier,'legacy_fit',lambda p,c:{})
 monkeypatch.setattr(m.origin.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
 d=pd.date_range('2015-02-01',periods=60);y=np.resize([0.,.5,2.,4.],60)
 p=pd.DataFrame(dict(ticker='a',date=d,tp=d+pd.Timedelta(days=1),h=1,B=1.,rv=y,target_jump=np.minimum(.3,y),x5=np.arange(60)%2,x22=np.arange(60)%3==0,x63=np.arange(60)%5==0,t5=np.arange(60)%2,t22=np.arange(60)%2,t63=np.arange(60)%2,N=4,e=2))
 cut=d[35];query=p[p.date>=cut].copy().reset_index(drop=True);model=m.fit(p,cut);expected=m.predict(query,model,True)
 for idx in (3,4):
  np.testing.assert_array_equal(expected[idx][:,0],expected[idx][:,1]);np.testing.assert_array_equal(expected[idx][:,0],expected[idx][:,2])
 altered=p.copy();altered.loc[altered.tp>=cut,['rv','target_jump','B']]=[1e9,1e9,999]
 for history in [p[p.tp<cut].copy(),altered]:
  fit=m.fit(history,cut)
  for key,c in model[1][1,'a']['co'].items():np.testing.assert_array_equal(c['beta'],fit[1][1,'a']['co'][key]['beta'])
  for a,b in zip(expected,m.predict(query,fit,True)):np.testing.assert_array_equal(a,b)
 for a,b in zip(expected,m.predict(query.assign(rv=1e9,tp=pd.Timestamp('2099-01-01')),model,True)):np.testing.assert_array_equal(a,b)

def test_scenario():
 r=1.1;benefit=.1*(1/r+np.log(r)-1);harm=.1*(r-np.log(r)-1)
 assert f'{benefit:.6f}'=='0.000440' and f'{harm:.6f}'=='0.000469'

def test_no_permission_no_io():
 for end in ('2016-12-31','2018-12-31','2019-12-31','2026-03-02'):
  with pytest.raises(AssertionError):m.read_raw(end)
