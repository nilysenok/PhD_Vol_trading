"""Independent K519 synthetic checks before observations."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
spec=importlib.util.spec_from_file_location('audit516',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug516.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_gain_identity_both_directions_ties_and_zero_continuation():
 A=np.array([2.,.5,1.,1.+1e-10]);B=np.ones(4)
 g=np.log1p((A-B)/B);u=(B-A)/A
 for y in (.2,1.,4.):
  D=-(y/B)*u-g
  np.testing.assert_allclose(D,a.basis.loss(y,B)-a.basis.loss(y,A),rtol=1e-12,atol=1e-14)
 np.testing.assert_array_equal(-0*u-g,-g)
 assert g[2]==0 and u[2]==0


def test_derivative_and_convex_segment_reference():
 r=np.array([.1,1.,3.,5.]);BA=np.array([.4,.7,1.3,2.]);u=BA-1;parent=.3
 def objective(w):return np.sum(r*w*u-np.log((1-w)+w*BA))+11*(w-parent)**2
 for w in (.1,.5,.9):
  finite=(objective(w+1e-6)-objective(w-1e-6))/2e-6
  np.testing.assert_allclose(a.derivative(w,r,u,BA,parent),finite,rtol=1e-8,atol=1e-8)
 answer=a.optimal(r,u,BA,parent)
 reference=minimize_scalar(objective,bounds=(0,1),method='bounded',options={'xatol':1e-14})
 assert objective(answer)<=reference.fun+1e-12
 assert abs(a.derivative(answer,r,u,BA,parent))<1e-12


def test_optimizer_exact_empty_and_endpoints():
 empty=np.array([]);assert a.optimal(empty,empty,empty,.37)==.37
 r=np.full(100,10.);u=np.full(100,-.5);BA=np.full(100,.5)
 assert a.optimal(r,u,BA,0)==1
 assert a.optimal(np.ones(100),u,BA,0)==0
 assert a.optimal(np.zeros(100),np.ones(100),np.full(100,2.),0)==1


def test_frequency_and_size_not_only_winning_frequency():
 d=np.array([1.]*10+[-20.]);s=a.stats(d)
 assert s[0]<0 and s[1]>.5 and s[1]*s[3]<s[2]*s[4]
 z=a.stats(np.zeros(10));assert z[0]==0 and z[3]==z[4]==0
 parent=(.1,.2,.3,.4,.5);assert a.stats(np.array([]),parent)==parent


def raw():
 dates=pd.date_range('2014-06-02',periods=60,freq='B')
 return pd.concat([pd.DataFrame(dict(ticker=t,date=dates,rv=np.arange(1.,61.)+j)) for j,t in enumerate(a.TICKERS)],ignore_index=True)


def test_A_B_exact_windows_and_future_delete_fixed_queries():
 r=raw();date=np.sort(r.date.unique())[30];q=pd.DataFrame(dict(ticker=['AFLT'],date=[date]));p=a.features(r,q)
 assert p.A.iloc[0]==28. and p.B.iloc[0]==19.5
 future=r.copy();future.loc[future.date>=date,'rv']=1e10
 pd.testing.assert_frame_equal(p,a.features(future,q),check_exact=True)
 pd.testing.assert_frame_equal(p,a.features(r[r.date<date],q),check_exact=True)


def training():
 p=pd.DataFrame(dict(ticker=['AFLT'],h=[1],tp=pd.to_datetime(['2014-12-01']),B=[1.],A=[2.],W=[1.],r=[2.],sign=[1.],u=[-.5],BA=[.5],g=[np.log(2)]))
 p['advantage']=-p.r*p.u-p.g
 return p


def test_global_parent_and_empty_cell_exact_B():
 p=training();model=a.fit(p,'2015-01-01');own=model['models'][1,1,1,'AFLT'];other=model['models'][1,1,1,'ALRS']
 assert own[0]==own[1]==other[0]==other[1]==1 and own[2]>0 and other[2]>0
 np.testing.assert_array_equal(model['models'][22,-1,0,'AFLT'],0.)
 query=p.drop(columns=['tp','r','advantage']).copy();V,w=a.predict(query,model)
 assert V[0,0]==V[0,1]==2 and V[0,2]>1
 query['W']=np.nan;V,w=a.predict(query,model);np.testing.assert_array_equal(V,1.);np.testing.assert_array_equal(w,0.)
 query['B']=np.nan;query['A']=np.nan;query['u']=np.nan;V,w=a.predict(query,model);assert np.isnan(V).all()


def test_training_maturity_zero_and_future_mutation():
 p=training();future=p.copy();future['tp']=pd.Timestamp('2015-01-01');future['r']=0.;future['advantage']=999.
 q=pd.concat([p,future],ignore_index=True);a1=a.fit(q,'2015-01-01');a2=a.fit(p,'2015-01-01')
 for key in a1['models']:np.testing.assert_array_equal(a1['models'][key],a2['models'][key])
 p['r']=0.;p['advantage']=-p.g;assert a.fit(p,'2015-01-01')['zeros']==1


def test_tie_forecasts_return_B_and_zero_weight():
 p=training();m=a.fit(p,'2015-01-01');q=p.copy();q['A']=1.;q['BA']=1.;q['u']=0.;q['sign']=0.
 V,w=a.predict(q,m);np.testing.assert_array_equal(V,1.);np.testing.assert_array_equal(w,0.)


def test_gate():
 assert not a.EARLY_APPROVED and not a.FINAL_APPROVED
 with pytest.raises(AssertionError,match='permission'):a.read_raw('2018-12-31')
 with pytest.raises(AssertionError,match='early'):a.early()
 with pytest.raises(AssertionError,match='final-period'):a.audit_final()


def test_missing_W_uses_B_but_missing_B_preserves_baseline():
 r=raw();dates=np.sort(r.date.unique());r.loc[r.ticker.eq('VTBR')&r.date.eq(dates[10]),'rv']=0
 query=pd.DataFrame(dict(ticker=['AFLT','VTBR'],date=[dates[30]]*2,h=[1,1]));p=a.pairs(r);U=np.array([999.,888.])
 X,ready,w=a.levels(r,p,query,U,'full')
 np.testing.assert_array_equal(ready,[[True]*3,[False]*3]);np.testing.assert_array_equal(w,0.)
 np.testing.assert_array_equal(X[0],[19.5]*3);np.testing.assert_array_equal(X[1],[888.]*3)
 base=pd.DataFrame(dict(w=[0.,0.],f_harj=U,L=U,C=1.,M=1.,D=0.));base[a.basis.BASE]=U
 for j in range(3):
  F,B,b=a.basis.mixture(base,X,ready[:,j],j)
  assert F[0]!=U[0] and b[0,j]>0 and F[1]==U[1] and not b[1].any()


def test_initial_frozen_fit_and_following_quarter(monkeypatch):
 r=raw();q=pd.DataFrame(dict(ticker=['AFLT']*2,date=pd.to_datetime(['2017-01-03','2017-04-03']),h=[1,1]));calls=[]
 monkeypatch.setattr(a,'fit',lambda p,cutoff:calls.append(cutoff) or cutoff)
 monkeypatch.setattr(a,'predict',lambda query,model:(np.ones((len(query),3)),np.zeros((len(query),3))))
 a.levels(r,pd.DataFrame(),q,np.ones(2),'full')
 assert calls==[pd.Timestamp('2016-01-01'),pd.Timestamp('2017-04-01')]
 calls.clear();q['date']=pd.to_datetime(['2019-01-03','2019-04-03'])
 a.levels(r,pd.DataFrame(),q,np.ones(2),'T2019')
 assert calls==[pd.Timestamp('2018-01-01'),pd.Timestamp('2019-04-01')]
