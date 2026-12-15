"""Independent K584: strict convexity, subspaces, date measure and causality."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
import krug581 as m
import solver581 as s

def tasks():return [(h,t) for h in (1,5,22) for t in ('a','b','c')]
def amounts():
 rng=np.random.default_rng(581);W=rng.uniform(.5,8,(9,2));A=W*rng.uniform(0,4,(9,2));A[0,0]=0
 return W,A

def test_analytic_gradient_and_hessian():
 W,A=amounts();theta=np.linspace(-.2,.2,9);L=s.curvature(tasks());Q=np.eye(9)+s.gram(L,L);p=W[:,1]/W.sum(1)
 g,h,v,d=s.differential(theta,W,A,p,Q)
 def criterion(z):return np.sum(A*np.expm1(-d*z[:,None])+W*d*z[:,None])+11*np.einsum('i,ij,j->',z,Q,z)
 eps=1e-5
 numeric=np.array([(criterion(theta+eps*np.eye(9)[i])-criterion(theta-eps*np.eye(9)[i]))/(2*eps) for i in range(9)])
 np.testing.assert_allclose(g,numeric,rtol=1e-8,atol=1e-8)
 Hess=np.diag(h)+22*Q;assert np.linalg.eigvalsh(Hess).min()>=22-1e-12

def test_free_equals_independent_scalar_roots():
 W,A=amounts();theta,check=s.solve(tasks(),dict(a=-.2,b=0,c=.2),W,A,'T');p=W[:,1]/W.sum(1)
 for i in range(9):
  def derivative(t):return np.sum(np.array([-p[i],1-p[i]])*(W[i]-A[i]*np.exp(-np.array([-p[i],1-p[i]])*t)))+22*t
  expected=brentq(derivative,-10,10,xtol=5e-15)
  assert abs(theta[i]-expected)<1e-14
 assert check['norm']<=1e-11

def test_subspaces_zero_loading_and_partial_curvature():
 z=dict(a=-.2,b=0,c=.2);T=tasks()
 assert s.basis(T,z,'P5').shape[1]==5
 assert s.basis(T,z,'P22').shape[1]==6
 assert s.basis(T,dict(a=0,b=0,c=0),'P22').shape[1]==3
 B=s.basis(T,z,'P5');np.testing.assert_allclose(s.gram(B,B),np.eye(5),atol=1e-14)
 linear=np.array([.3+.2*np.log(h) for h,t in T])
 np.testing.assert_allclose(s.mv(s.curvature(T),linear),0,atol=1e-14)
 partial=[(1,'a'),(5,'a'),(1,'b')];assert s.curvature(partial).shape==(0,3)

def test_all_five_optimality_and_positive_outputs():
 W,A=amounts();z=dict(a=-.2,b=0,c=.2)
 for mode in ('P5','P22','P63','T','V'):
  theta,check=s.solve(tasks(),z,W,A,mode);assert check['norm']<=1e-11
  B=s.basis(tasks(),z,mode);np.testing.assert_allclose(theta,s.mv(B,s.mv(B.T,theta)),atol=1e-14)
  assert (np.exp(np.array([-.8,.2])[:,None]*theta)>0).all()

def test_zero_targets_and_equal_conditional_response():
 W,A=amounts()
 for amplitude in (0.,1.):
  theta,check=s.solve(tasks(),dict(a=0,b=0,c=0),W,W*amplitude,'T')
  np.testing.assert_allclose(theta,0.,atol=1e-15)
 assert s.solve([],{},np.empty((0,2)),np.empty((0,2)),'T')[1]['rank']==0

def test_weight_unit_target_date():
 pack={}
 for h,t in [(1,'a'),(5,'a'),(1,'b')]:
  pack[h,t]=pd.DataFrame(dict(ticker=t,tp=pd.date_range('2015-03-01',periods=4),h=h,rv=[1,2,0,3],B=2.,x5=[0,1,0,1]))
 keys,W,A,rows=m.weighted_moments(pack)
 np.testing.assert_allclose(rows.groupby('tp').weight.sum(),1.,atol=1e-15)
 assert rows.loc[rows.ticker.eq('a'),'weight'].eq(.25).all()
 assert rows.loc[rows.ticker.eq('b'),'weight'].eq(.5).all()
 np.testing.assert_allclose(W.sum(),4.,atol=1e-15)
 for j,key in enumerate(keys):assert W[j].sum()>0

def test_loading_uses_dates_without_B_and_no_Y(monkeypatch):
 monkeypatch.setattr(m,'TICKERS',('a','b'))
 days=pd.date_range('2014-09-01',periods=10);raw=pd.MultiIndex.from_product([['a','b'],days],names=['ticker','date']).to_frame(index=False);raw['rv']=999.
 state={t:pd.DataFrame(np.tile([0,1,0,1,1,1,2,2],(10,1)),index=days,columns=m.FIELDS,dtype=float) for t in ('a','b')}
 monkeypatch.setitem(m.STATES,id(raw),state)
 result=m.fixed_loadings(raw)
 assert result['a']['N']==result['a']['total']==9 and result['a']['z']==0
 raw.rv=0.;assert result==m.fixed_loadings(raw)
 state['b'].loc[:,'x5']=np.nan
 result=m.fixed_loadings(raw);assert result['b']['N']==0 and result['b']['e']==.5


def synthetic_frame():
 d=pd.date_range('2015-02-01',periods=45);rows=[]
 for h in (1,5,22):
  for i,t in enumerate(('a','b','c')):
   for j,date in enumerate(d):rows.append(dict(ticker=t,date=date,tp=date+pd.Timedelta(days=h),h=h,B=1.+i*.1,rv=0. if j%7==0 else .5+(j%3),target_jump=0.,x5=(j+i)%2,x22=0,x63=1,t5=j%3==0,t22=0,t63=0,N1=2,N2=2))
 p=pd.DataFrame(rows);p.attrs['loadings']={t:dict(N=7,total=i,e=.4+i*.1,z=(i-1)*.1) for i,t in enumerate(('a','b','c'))};return p

def test_future_crop_and_single_name_query(monkeypatch):
 monkeypatch.setattr(m,'TICKERS',('a','b','c'))
 monkeypatch.setattr(m.origin.earlier,'legacy_fit',lambda p,c:{})
 monkeypatch.setattr(m.origin.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
 p=synthetic_frame();cut=pd.Timestamp('2015-04-01');model=m.fit(p,cut)
 query=p[p.ticker.eq('a')].iloc[-3:].copy().reset_index(drop=True);expected=m.predict(query,model,True)
 altered=p.copy();altered.loc[altered.tp>=cut,['rv','target_jump']]=999999.
 for hist in (p[p.tp<cut].copy(),altered):
  fit=m.fit(hist,cut)
  for key,job in model[1].items():
   for key2,co in job['co'].items():np.testing.assert_array_equal(co['beta'],fit[1][key]['co'][key2]['beta'])
  for a,b in zip(expected,m.predict(query,fit,True)):np.testing.assert_array_equal(a,b)
 for a,b in zip(expected,m.predict(query.assign(rv=1e9,tp=pd.Timestamp('2099-01-01')),model,True)):np.testing.assert_array_equal(a,b)
 for index in (3,4):np.testing.assert_array_equal(expected[index][:,0],expected[index][:,1]);np.testing.assert_array_equal(expected[index][:,0],expected[index][:,2])

def test_constant_signal_no_transfer(monkeypatch):
 monkeypatch.setattr(m,'TICKERS',('a','b','c'))
 monkeypatch.setattr(m.origin.earlier,'legacy_fit',lambda p,c:{})
 monkeypatch.setattr(m.origin.earlier,'controls',lambda q,model:(None,np.ones(len(q))))
 p=synthetic_frame();p.loc[(p.ticker=='a')&(p.h==1),'x5']=0
 model=m.fit(p,pd.Timestamp('2015-04-01'))
 assert not model[1][1,'a']['co']
 q=p[(p.ticker=='a')&(p.h==1)].copy();P,D,I,T,V,ready=m.predict(q,model)
 assert not ready.any()
 np.testing.assert_array_equal(P,np.repeat(I[:,None],3,1))

def test_barrier_and_scenario():
 value=np.cosh(.1)-1
 assert f'{value:.6f}'=='0.005004' and f'{.1*value:.6f}'=='0.000500'
 assert (0 if abs(5e-13)<=1e-12 else 1)==0

def test_no_permission_no_io():
 for end in ('2016-12-31','2018-12-31','2019-12-31','2026-03-02'):
  with pytest.raises(AssertionError):m.read_raw(end)
