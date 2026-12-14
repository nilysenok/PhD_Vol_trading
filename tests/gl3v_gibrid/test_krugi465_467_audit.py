from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked465',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi465_467.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def test_exact_endpoints_and_equal_experts():
 F0=np.array([.1,2.,13.]);F1=np.array([.2,.7,26.]);np.testing.assert_array_equal(a.harmonic(F0,F1,[0.,0.,0.]),F0);np.testing.assert_array_equal(a.harmonic(F0,F1,[1.,1.,1.]),F1)
 np.testing.assert_array_equal(a.harmonic(F0,F0,[.1,.5,.9]),F0)


def test_empty_history_zero_r_and_boundary_optima():
 assert a.minimize([],[],17,0)==0 and a.minimize([],[],5,.37)==.37
 assert a.minimize(np.zeros(7),np.ones(7),5,.37)==.37
 assert a.minimize(np.ones(50),np.full(50,.1),17,0)==1.
 assert a.minimize(np.ones(50),np.full(50,5.),17,0)==0.


def test_interior_closed_form_and_direct_gradient_precision():
 from decimal import Decimal,localcontext
 #r=1, y=1/2, penalty1, prior0 has root(-3+sqrt17)/4.
 root=(-3+np.sqrt(17))/4;w=a.minimize([1.],[.5],1,0);np.testing.assert_allclose(w,root,rtol=1e-12,atol=1e-14)
 r=np.array([-.5,.2,1.]);y=np.array([.3,1.7,2.1])
 with localcontext() as c:
  c.prec=60
  exact=sum((Decimal.from_float(float(v))*(Decimal.from_float(float(z))-1/(1+Decimal('.37')*Decimal.from_float(float(v)))) for v,z in zip(r,y)),Decimal(0))+Decimal(17)*(Decimal('.37')-Decimal('.2'))
  np.testing.assert_allclose(a.gradient(.37,r,y,17,.2),float(exact),rtol=1e-12,atol=1e-14)


def test_gradient_strict_monotonic_and_stationarity():
 r=np.array([-.5,.2,.3,1.]*10);y=np.array([.1,.8,1.2,.4]*10);g=[a.gradient(w,r,y,17,0) for w in np.linspace(0,1,41)];assert (np.diff(g)>0).all()
 w=a.minimize(r,y,17,0);assert 0<w<1 and abs(a.gradient(w,r,y,17,0))<1e-12


def sample():
 dates=pd.date_range('2000-01-01',periods=5);p=pd.DataFrame(dict(ticker=['A','B']*5,date=dates.repeat(2),tp=(dates+pd.Timedelta(days=1)).repeat(2),rv=[4.]*10));p[a.BASE]=1.;return p,np.full(10,2.)


def test_paper_empty_follows_market_and_strict_maturity():
 p,F=sample();m,w=a.weights(p,F,5);np.testing.assert_array_equal(m[:4],0.);np.testing.assert_array_equal(w[:4],0.);assert (m[4:]>0).all()
 q=p.copy();q.loc[q.ticker.eq('B'),'tp']=pd.Timestamp('2000-01-20');m,w=a.weights(q,F,5);np.testing.assert_array_equal(w[1::2],m[1::2])


def test_no_target_truncation_and_future_mutation_removal():
 p,F=sample();cut=pd.Timestamp('2000-01-04');past=p.date.le(cut).to_numpy();future=p.tp.ge(cut).to_numpy();base=a.weights(p,F,5);changed=p.copy();changed.loc[future,'rv']=1e10
 for other in (a.weights(changed,F,5,query_mask=past),a.weights(p,F,5,query_mask=past,history_mask=~future)):
  for x,y in zip(base,other):np.testing.assert_array_equal(x[past],y[past])
 high=p.copy();high.rv=100.;m,w=a.weights(high,F,5);assert (m[4:]>base[0][4:]).all();np.testing.assert_array_equal(m[4:],1.)


def test_single_paper_permutation_and_harmonic_interval():
 p,F=sample();m,w=a.weights(p,F,5);perm=np.arange(len(p))[::-1];q=p.iloc[perm].reset_index(drop=True);mm,ww=a.weights(q,F[perm],5)
 np.testing.assert_array_equal(mm,m[perm]);np.testing.assert_array_equal(ww,w[perm]);mixed=a.harmonic(p[a.BASE],F,w);assert ((mixed>=np.minimum(p[a.BASE],F))&(mixed<=np.maximum(p[a.BASE],F))).all()
