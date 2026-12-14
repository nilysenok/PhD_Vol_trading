from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('a502',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krug502.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def data():
 p=pd.DataFrame(dict(ticker=['A','B','A','B'],date=pd.to_datetime(['2019-01-01','2019-01-01','2019-01-02','2019-01-02']),tp=pd.to_datetime(['2019-01-02','2019-01-02','2019-01-03','2019-01-03']),a=[0,1,1,0],v=[1,0,1,0]))
 return p

def brute(H,y,hg,Q,qg,b,mask=None):
 mask=np.ones(len(H),bool) if mask is None else mask;out=[]
 for i,q in Q.iterrows():
  allpast=(H.tp<q.date).to_numpy()&mask;gp=allpast&(hg==qg[i]);own=gp&H.ticker.eq(q.ticker).to_numpy()
  A=(sum(y[allpast])+17*b)/(allpast.sum()+17);G=(sum(y[gp])+17*A)/(gp.sum()+17);out.append((sum(y[own])+17*G)/(own.sum()+17))
 return np.array(out)

def test_mean_all_three_priors_and_strict_boundary():
 H=data();Q=H.copy();Q['date']=pd.to_datetime(['2019-01-01','2019-01-02','2019-01-03','2019-01-04']);y=np.array([2.,3.,5.,8.]);hg=np.array([0,1,1,0]);qg=np.array([0,1,0,1])
 for mask in (None,np.array([1,0,1,0],bool),np.zeros(4,bool)):
  np.testing.assert_allclose(a.mean3(H,y,hg,Q,qg,1.,mask),brute(H,y,hg,Q,qg,1.,mask),rtol=0,atol=1e-15)
 # Constant group still has both group and paper shrinkage.
 z=np.zeros(4,int);r=a.mean3(H,y,z,Q,z,1.);assert r[0]==r[1]==1 and r[-1]!=np.mean(y)

def test_positive_severity_uses_only_positive_rows_and_zero_prior():
 H=data();Q=H.copy();Q['date']=pd.Timestamp('2019-01-10');y=np.array([0.,2.,0.,4.]);g=np.array([0,1,0,1]);qg=np.array([0,1,1,0])
 v=a.mean3(H,y,g,Q,qg,0,y>0);np.testing.assert_allclose(v,brute(H,y,g,Q,qg,0,y>0),rtol=0,atol=1e-15)
 np.testing.assert_array_equal(a.mean3(H,np.zeros(4),g,Q,qg,0,np.zeros(4,bool)),0.)
 assert (v>0).all() # Empty group retains the positive-only global prior, not an invented zero observation.

def test_jump_common_six_boundary_and_conservation():
 p=pd.DataFrame(dict(ticker=list('ABCDEFG'),tp=[pd.Timestamp('2019-01-02')]*7,rv=np.full(7,2.)));p[a.BASE]=4.
 j=np.array([1.,1.,1.,1.,1.,.99,0.]);x,common=a.labels(p,j);assert not common.any();np.testing.assert_array_equal(x[:,2],0.)
 j[5]=1.;x,common=a.labels(p,j);assert common.all();np.testing.assert_array_equal(x[:,1],0.);np.testing.assert_allclose(x.sum(axis=1),.5)
 bad=j.copy();bad[0]=3.
 with pytest.raises(AssertionError):a.labels(p,bad)

def test_calendar_all17_before_horizon_filter():
 cal=pd.DataFrame(dict(ticker=[str(i) for i in range(17)],date=[pd.Timestamp('2019-01-01')]*17,a=[1]*6+[0]*11,v=[1]*5+[0]*12))
 query=cal.iloc[:5].copy();ca,cv=a.calendar_counts(cal,query);np.testing.assert_array_equal(ca,1);np.testing.assert_array_equal(cv,0)
 with pytest.raises(AssertionError):a.calendar_counts(cal.iloc[:5],query)
 cal.loc[5,'v']=1;np.testing.assert_array_equal(a.calendar_counts(cal,query)[1],1)

def test_rules_frequency_severity_and_no_clipping():
 H=data();Q=H.copy();Q['date']=pd.Timestamp('2019-01-10');y=np.array([[1.,2.,0.],[2.,0.,3.],[1.,4.,0.],[3.,0.,5.]])
 cal=pd.DataFrame([dict(ticker=str(i),date=d,a=int(i<6),v=int(i<5)) for d in pd.date_range('2019-01-01','2019-01-10') for i in range(17)])
 z=np.zeros(4,int)
 for rule in ('P5','P22','P63'):
  x=a.estimates(H,Q,y,rule,cal,cal);assert x.shape==(4,3) and np.isfinite(x).all()
  np.testing.assert_allclose(x[:,0],brute(H,y[:,0],H.a.to_numpy()+2*H.v.to_numpy() if rule=='P5' else z,Q,Q.a.to_numpy()+2*Q.v.to_numpy() if rule=='P5' else z,1),rtol=0,atol=1e-15)
  if rule=='P22':
   p=brute(H,(y[:,1]>0).astype(float),H.a.to_numpy(),Q,Q.a.to_numpy(),0);v=brute(H,y[:,1],H.v.to_numpy(),Q,Q.v.to_numpy(),0,y[:,1]>0);np.testing.assert_allclose(x[:,1],p*v,rtol=0,atol=1e-15)
 huge=a.estimates(H,Q,y*10000,'P5',cal,cal);assert huge.max()>2

def test_future_targets_cannot_change_past_estimate():
 H=data();Q=H.iloc[:2].copy();Q['date']=pd.Timestamp('2019-01-03');y=np.arange(4.)+1;g=H.a.to_numpy();qg=Q.a.to_numpy()
 ref=a.mean3(H,y,g,Q,qg,1);y[H.tp.ge(Q.date.min()).to_numpy()]=1e20;np.testing.assert_array_equal(ref,a.mean3(H,y,g,Q,qg,1))

def test_prediction_dividend_protected_and_unbounded():
 p=pd.DataFrame(dict(C=[2.,2.],M=[3.,3.],w=[.25,.25],f_harj=[4.,4.],L=[8.,8.],D=[10.,10.]))
 x=np.array([[1.,0.,0.],[20.,30.,50.]])
 np.testing.assert_array_equal(a.prediction(p,x),[62.,4220.]);p.D+=5.;np.testing.assert_array_equal(a.prediction(p,x),[72.,4230.])

def test_real_data_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError):a.gate()
