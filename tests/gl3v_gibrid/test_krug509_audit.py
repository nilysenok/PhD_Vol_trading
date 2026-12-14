from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked509',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krug509.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def sample(n=300):return pd.DataFrame(dict(ticker=['A']*n,date=pd.date_range('2000-01-01',periods=n),rv=np.exp(-8+.03*np.sin(np.arange(n)*.1)),jump=np.zeros(n)))

def test_constant_history_and_weight_orientation():
 for h in (1,5,22):
  w=a.weights(h);assert len(w)==252 and w[-1]==w.max() and np.all(np.diff(w)>0);np.testing.assert_allclose(w.sum(),1.,rtol=1e-12,atol=1e-14);np.testing.assert_allclose(a.levels(np.full(252,.0002),h),.0002,rtol=1e-12,atol=1e-14)


def test_linear_log_paths_and_asymmetric_inertia():
 for h in (1,5,22):
  for slope in (.005,-.005):
   log=-8+slope*np.arange(252);m=np.sum(a.weights(h)*log);d=h*slope;expected=[np.exp(m),np.exp(m+np.pi*d*d/4),np.exp(m+d)];np.testing.assert_allclose(a.levels(np.exp(log),h),expected,rtol=1e-12,atol=1e-14)


def test_adjacent_h_lag_pairs_against_explicit_loop():
 log=-8+.05*np.sin(np.arange(252)*.47)+.001*np.arange(252);rv=np.exp(log)
 for h in (1,5,22):
  log2=np.log(rv);d=np.array([log2[t]-log2[t-h] for t in range(h,252)]);pairs=[(log2[t]-log2[t-h],log2[t-h]-log2[t-2*h]) for t in range(2*h,252)];v=np.pi/2*np.mean([abs(u*v) for u,v in pairs]);z=[np.sign(u)*min(abs(u),abs(v)) if u*v>0 else 0 for u,v in pairs];m=np.sum(a.weights(h)*log2);mad=np.median(abs(d-np.median(d)));expected=[np.exp(m+.25*(mad/.6744897501960817)**2),np.exp(m+v/2),np.exp(m)*np.mean(np.exp(z))];np.testing.assert_allclose(a.levels(rv,h),expected,rtol=1e-12,atol=1e-14)


def test_isolated_outlier_robust_MAD_and_reversals():
 log=np.full(252,-8.);log[100]+=2.;rv=np.exp(log)
 for h in (1,5,22):
  m=np.sum(a.weights(h)*np.log(rv));V=a.levels(rv,h);np.testing.assert_allclose(V[0],np.exp(m),rtol=1e-12,atol=1e-14);np.testing.assert_allclose(V[2],np.exp(m),rtol=1e-12,atol=1e-14)
 log=-8+.2*np.where(np.arange(252)%2,1,-1);V=a.levels(np.exp(log),1);m=np.sum(a.weights(1)*np.log(np.exp(log)));np.testing.assert_allclose(V[2],np.exp(m),rtol=1e-12,atol=1e-14);assert V[1]>np.exp(m)


def test_scale_equivariance():
 rv=sample(252).rv.to_numpy()
 for h in (1,5,22):np.testing.assert_allclose(a.levels(rv*100,h),a.levels(rv,h)*100,rtol=1e-12,atol=1e-14)


def test_history252_exact_strict_current_date_and_future_change():
 p=sample();query=pd.DataFrame(dict(ticker=['A','A'],date=p.date.iloc[[251,252]].to_numpy()));U=np.array([.003,.004]);V,date,warm=a.activity(query,p,22,U);assert not warm[0] and warm[1];np.testing.assert_array_equal(V[0],U[0]);np.testing.assert_allclose(V[1],a.levels(p.rv.iloc[:252],22),rtol=1e-12,atol=1e-14);assert pd.isna(date[0]) and date[1]==p.date.iloc[251].to_datetime64()
 changed=p.copy();cut=p.date.iloc[252];changed.loc[changed.date>=cut,'rv']=1e10
 for raw in [changed,p.loc[p.date<cut]]:
  got=a.activity(query,raw,22,U)
  for actual,expected in zip(got,(V,date,warm)):np.testing.assert_array_equal(actual,expected)


def test_invalid_RV_J_skipped_and_duplicate_dates_rejected():
 p=sample(257);p.loc[0,'rv']=0;p.loc[1,'rv']=np.nan;p.loc[2,'jump']=-1;p.loc[3,'jump']=p.rv.iloc[3]+1;p.loc[4,'jump']=np.nan;assert len(a.eligible(p))==252
 q=pd.DataFrame(dict(ticker=['A'],date=[p.date.iloc[-1]+pd.Timedelta(days=1)]));V,date,warm=a.activity(q,p,1,[.003]);assert warm[0];np.testing.assert_allclose(V[0],a.levels(p.rv.iloc[5:],1),rtol=1e-12,atol=1e-14)
 try:a.eligible(pd.concat([p,p.iloc[-1:]],ignore_index=True))
 except AssertionError:pass
 else:raise AssertionError('duplicate accepted')


def test_fixed_mix_dividend_coefficients_and_exact_cold_forecast():
 p=pd.DataFrame(dict(w=[.37],f_harj=[.0002],L=[.00031],C=[1.1],M=[.9],D=[.00003]));U=(p.w*p.f_harj+(1-p.w)*p.L).to_numpy();base=(p.C*(p.M*U+p.D)).to_numpy();p[a.BASE]=np.nextafter(base,np.inf);V=np.repeat(U[:,None],3,axis=1)
 for j in range(3):
  F,b,B=a.mixed(p,V,j,np.array([False]));np.testing.assert_array_equal(F,p[a.BASE]);np.testing.assert_array_equal(B,0.);assert b[0,j]==.25*p.C.iloc[0]*p.M.iloc[0] and np.count_nonzero(b)==1
  F,b,B=a.mixed(p,V*2,j,np.array([True]));expected=p.C*(p.M*(.75*U+.25*(2*U))+p.D);np.testing.assert_array_equal(F,expected);np.testing.assert_allclose(F-(p.C*p.D),p.C*p.M*1.25*U,rtol=1e-12,atol=1e-14)
