from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('a508',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krug508.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=[f'T{i:02}' for i in range(17)]

def query(dates,tickers=None):
 p=pd.DataFrame(dict(ticker=tickers or [U[0]]*len(dates),date=pd.to_datetime(dates),w=.25,f_harj=2.,L=6.,C=1.5,M=2.,D=.2));p[a.BASE]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)+p.D);return p

def test_kernel_normalized_fresh_first_horizon_changes_memory():
 w,z=a.kernel(1);np.testing.assert_allclose(w.sum(),1,rtol=0,atol=2e-16);np.testing.assert_allclose(z.sum(),1,rtol=0,atol=2e-16);assert (w>0).all() and (np.diff(w)<0).all();assert w[0]>a.kernel(22)[0][0]
 np.testing.assert_array_equal(z,w*w/np.sum(w*w))

def test_constant_paths_and_unit_scaling():
 p=np.tile(np.linspace(1.,2.,17),(252,1));M,R=a.components(p)
 for h in (1,5,22):
  V=a.profile(M,R,h);np.testing.assert_allclose(V,p[0,:,None]*np.ones((17,3)),rtol=1e-14,atol=1e-14)
  scaledM,scaledR=a.components(p*7);np.testing.assert_allclose(a.profile(scaledM,scaledR,h),V*7,rtol=1e-14,atol=1e-14)

def test_self_excluded_median_and_two_speed_separation():
 p=np.ones((252,17));p[:,0]=np.linspace(.2,2.,252);M,R=a.components(p);changed=p.copy();changed[:,0]*=100000;np.testing.assert_array_equal(a.components(changed)[0][:,0],M[:,0]);V=a.profile(M,R,5);w,_=a.kernel(5)
 np.testing.assert_allclose(V[0],[p[:,0].mean(),np.sum(w*p[:,0]),p[:,0].mean()],rtol=0,atol=1e-14)
 assert V[0,0]!=V[0,1]

def test_covariance_factor_constant_and_opposite_link():
 m=np.linspace(1.,5.,252);M=np.tile(m[:,None],(1,17));R=M.copy();V=a.profile(M,R,22);assert (V[:,2]>V[:,0]).all()
 opposite=a.profile(M,1/M,22);assert (opposite[:,2]<opposite[:,0]).all()
 np.testing.assert_allclose(a.profile(M,np.ones_like(M),22)[:,2],a.profile(M,np.ones_like(M),22)[:,0],rtol=1e-14,atol=1e-14)


def test_complete_positive_all17_calendar_and_start2014():
 dates=pd.date_range('2013-12-30',periods=8);raw=pd.DataFrame([dict(date=d,ticker=t,rv=1.) for d in dates for t in U]);raw=raw.loc[~(raw.date.eq(dates[3])&raw.ticker.eq(U[0]))];raw.loc[raw.date.eq(dates[4])&raw.ticker.eq(U[1]),'rv']=0.;raw.loc[raw.date.eq(dates[5])&raw.ticker.eq(U[2]),'rv']=np.nan
 good=a.joint_history(raw,U);assert list(good.index)==list(dates[[2,6,7]])
 with pytest.raises(AssertionError):a.joint_history(pd.concat([raw,raw.iloc[:1]]),U)

def test_exact_252_strict_boundary_and_cold_identity():
 dates=pd.date_range('2014-01-01',periods=254);matrix=pd.DataFrame(np.tile(np.linspace(1.,3.,254)[:,None],(1,17)),index=dates,columns=U);q=query([dates[251],dates[252]])
 V,good=a.features(q,matrix,5);assert good.tolist()==[False,True];np.testing.assert_array_equal(V[0],[5.,5.,5.])
 M,R=a.components(matrix.iloc[:252].to_numpy());np.testing.assert_allclose(V[1],a.profile(M[::-1],R[::-1],5)[0],rtol=0,atol=0)
 for j in range(3):
  F,B,b=a.prediction(q,V,j,good);assert F[0]==q[a.BASE].iloc[0] and B[0]==0;np.testing.assert_array_equal(np.delete(b,j,axis=1),0.);np.testing.assert_array_equal(b[:,j],.25*q.C*q.M)

def test_future_raw_input_and_future_outcomes_cannot_change_past():
 dates=pd.date_range('2014-01-01',periods=300);raw=pd.DataFrame([dict(date=d,ticker=t,rv=(1+i/100)*(1+j/20)) for i,d in enumerate(dates) for j,t in enumerate(U)]);q=query([dates[270],dates[280]],[U[0],U[5]])
 V,g=a.features(q,a.joint_history(raw,U),22);changed=raw.copy();changed.loc[changed.date.ge(dates[280]),'rv']=1e10
 V2,g2=a.features(q,a.joint_history(changed,U),22);np.testing.assert_array_equal(V,V2);np.testing.assert_array_equal(g,g2)
 q['rv']=1e50;q['tp']=pd.Timestamp('2026-02-03');V3,g3=a.features(q,a.joint_history(changed,U),22);np.testing.assert_array_equal(V,V3)


def test_fixed_quarter_and_dividend_separation():
 q=query(['2019-01-01']);V=np.array([[7.,8.,9.]]);F,B,b=a.prediction(q,V,1,np.array([True]));expected=1.5*(2*(.75*5+.25*8)+.2);np.testing.assert_array_equal(F,[expected]);np.testing.assert_array_equal(B,np.log(F/q[a.BASE]));q.D+=1.;F2,_,_=a.prediction(q,V,1,np.array([True]));np.testing.assert_allclose(F2-F,[1.5],rtol=0,atol=2e-15)

def test_gate_is_required():
 assert not a.APPROVED
 with pytest.raises(AssertionError):a.gate()
