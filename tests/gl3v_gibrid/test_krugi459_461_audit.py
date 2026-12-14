from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked459',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi459_461.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def sample(n=63):
 rng=np.random.default_rng(42);H=rng.normal(size=(n,9));latent=rng.normal(size=n);latent[-5:]*=3
 for j in range(7):H[:,j]=latent+.2*H[:,j]+.1*(j-3)*H[:,7]
 H[:,8]=2*latent+.3*H[:,8]+5*H[:,7];return H


def test_ridge_reference_and_identities_before_compression():
 H=sample();parts=a.components(H);A=H[:,7];loading=np.array([np.dot(A,H[:,j])/np.dot(A,A) for j in range(9)]);R=H-A[:,None]*loading
 Z=R[:,:7]/np.sqrt(np.mean(R[:,:7]**2,axis=0));u=R[:,8]/np.sqrt(np.mean(R[:,8]**2));b=np.linalg.lstsq(np.vstack([Z,np.eye(7)]),np.r_[u,np.zeros(7)],rcond=None)[0];f=Z@b
 np.testing.assert_allclose(parts[1],f*f,rtol=1e-12,atol=1e-14)
 np.testing.assert_array_equal(parts[2],parts[1]-parts[0]);np.testing.assert_allclose(parts[5],parts[1]+parts[3]+parts[4],rtol=1e-12,atol=1e-14)
 for h in (1,5,22):
  D=lambda x:np.mean(x[-h:])-np.mean(x)
  np.testing.assert_allclose(D(parts[1]),D(parts[0])+D(parts[2]),rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(D(parts[5]),D(parts[1])+D(parts[3])+D(parts[4]),rtol=1e-12,atol=1e-14)


def test_contrast_then_compression_and_unchanged_two_channels():
 H=sample();parts=a.components(H)
 for h in (1,5,22):
  out=[a.projection(H,h,n) for n in (459,460,461)]
  for x in out[1:]:np.testing.assert_array_equal(out[0][1:],x[1:])
  raw=np.mean(parts[2][-h:])-np.mean(parts[2]);np.testing.assert_allclose(out[2][0],raw/(1+abs(raw)),rtol=1e-12,atol=1e-14)
  assert (np.abs(out)<1).all()
 #Compression is nonlinear: the covariance mechanism is formed before compression.
 assert abs(a.projection(H,5,461)[0]-(a.projection(H,5,460)[0]-a.projection(H,5,459)[0]))>1e-6


def test_units_invariance():
 H=sample();scaled=H*np.array([2.,4.,8.,16.,.5,.25,32.,8.,4.])
 for n in (459,460,461):
  for h in (1,5,22):np.testing.assert_allclose(a.projection(H,h,n),a.projection(scaled,h,n),rtol=1e-12,atol=1e-14)


def test_zero_market_or_sector_or_stock_energy():
 H=sample();zero=H.copy();zero[:,7]=0.;sector=H.copy();sector[:,0]=sector[:,7];stock=H.copy();stock[:,8]=stock[:,7]
 for matrix in (zero,sector,stock):
  assert a.components(matrix) is None
  for n in (459,460,461):np.testing.assert_array_equal(a.projection(matrix,5,n),0.)


def test_window63_excludes_query_short_NaT_and_freshness():
 H=sample(80);days=pd.date_range('2019-01-01',periods=80);panel=pd.DataFrame(H,index=days)
 q=pd.DataFrame(dict(ticker=['A']*6,date=[days[0],days[62],days[63],days[65],days[-1]+pd.Timedelta(days=7),days[-1]+pd.Timedelta(days=8)]))
 x,d=a.query_features(q,{'A':panel},5,460);np.testing.assert_array_equal(x[:2],0.);assert pd.isna(d[:2]).all()
 np.testing.assert_array_equal(x[2],a.projection(H[:63],5,460));assert d[2]==np.datetime64(days[62]);np.testing.assert_array_equal(x[-1],0.);assert np.any(x[-2]!=0) and d[-1]==d[-2]==np.datetime64(days[-1])


def test_future_changes_do_not_change_any_query():
 H=sample(128);days=pd.date_range('2019-01-01',periods=128);panel=pd.DataFrame(H,index=days);cut=days[110];changed=panel.copy();changed.loc[changed.index>=cut]=1e6;q=pd.DataFrame(dict(ticker=['A'],date=[cut]))
 for n in (459,460,461):
  for h in (1,5,22):
   x,d=a.query_features(q,{'A':panel},h,n);y,e=a.query_features(q,{'A':changed},h,n);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e);assert np.any(x!=0)


def test_slopes_strict_maturity():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);other=p.copy();cut=pd.Timestamp('2000-01-05');other.loc[other.tp.ge(cut),'rv']=1e10
 for k in (5,22,63):
  for x,y in zip(a.slopes.regression(p,X,k),a.slopes.regression(other,X,k)):np.testing.assert_array_equal(x[p.date.le(cut)],y[p.date.le(cut)])
