from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked477',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi477_479.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def sample(days=67,stocks=14,alternating=False):
 dates=pd.date_range('2000-01-01',periods=days);tickers=[f'T{i:02}' for i in range(stocks)];rows=[];closes=[]
 for i,date in enumerate(dates):
  z=np.full(50,.1)
  if alternating:z[9 if i%2 else 29]=1.
  if i==64:z[9]=10.
  closes.append(100*np.exp(np.r_[0.,np.cumsum(z)]))
  for j,ticker in enumerate(tickers):
   r=np.full(51,.1)
   if i==64 and j<2:r[10]=(-1 if j==0 else 1)*10.
   rows.extend((ticker,date+pd.Timedelta(minutes=600+10*b),v) for b,v in enumerate(r))
 return pd.DataFrame(rows,columns=['ticker','timestamp','r']),pd.DataFrame(closes,index=dates),tickers


def test_previous_63_profile_and_current_not_included():
 values=np.random.default_rng(42).normal(size=(66,51));p=a.past_profiles(values);assert np.isnan(p[:63]).all();np.testing.assert_allclose(p[63],(values[:63]**2/(values[:63]**2).sum(axis=1)[:,None]).mean(axis=0),rtol=1e-12,atol=1e-14)
 changed=values.copy();changed[63]*=9;np.testing.assert_array_equal(a.past_profiles(changed)[63],p[63]);assert np.any(a.past_profiles(changed)[64]!=p[64])
 np.testing.assert_allclose(a.past_profiles(values*7)[63:],p[63:],rtol=1e-12,atol=1e-14)


def test_uniform_profile_exact_mechanism_and_scale():
 r=np.full((13,51),.1);r[0,10]=-2.;r[1,10]=2.;z=np.full(50,.1);z[9]=2.;pr=np.full_like(r,1/51);pz=np.full(50,1/50)
 raw=a.energies(r,9*a.previous.previous.variance(r),z,a.previous.variance50(z[None,:])[0])
 for n in a.RULES:
  np.testing.assert_allclose(a.moments(r,z,pr,pz,n),raw,rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(a.moments(r*3,z*2,pr,pz,n),raw*9,rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(a.moments(-r,-z,pr,pz,n),raw,rtol=1e-12,atol=1e-14)


def test_coincidences_strict_threshold_shared_and_no_bar0():
 r=np.full((13,51),.1);r[0,10]=-2.;r[1,10]=2.;r[2,0]=20.;z=np.full(50,.1);z[9]=2.;v=a.energies(r,np.ones(13),z,1/9)
 assert v[0,1]==3 and v[1,2]==3 and v[0,3]==3 and v[1,3]==3;np.testing.assert_array_equal(v[2,1:],0.)
 q=r.copy();q[1,10]=1.;np.testing.assert_array_equal(a.energies(q,np.ones(13),z,1/9)[:,3],0.)
 z[9]=1.;np.testing.assert_array_equal(a.energies(r,np.ones(13),z,1/9)[:,1:],0.)


def test_warmup_and_13_profile_eligible_stocks_not_future_selection():
 p,rvi,tickers=sample();p=p.loc[~(p.ticker.eq(tickers[-1])&p.timestamp.dt.normalize().eq(rvi.index[0]))]
 items=a.prepared(p,rvi,tickers);assert items[0][0]==rvi.index[63] and len(items[0][1])==13;assert len(items[1][1])==14
 for n in a.RULES:assert a.daily(items,n).date.min()==rvi.index[63]
 short=p.loc[p.ticker.isin(tickers[:12])];assert a.prepared(short,rvi,tickers)==[]


def test_rvi_profile_all_own_days_without_stock_requirement():
 p,rvi,tickers=sample(134,13,alternating=True);p=p.loc[p.timestamp.dt.normalize().isin(rvi.index[::2])];items=a.prepared(p,rvi,tickers)
 assert items[0][0]==rvi.index[126]
 z=np.log(rvi.to_numpy()[:,1:]/rvi.to_numpy()[:,:-1]);expected=a.past_profiles(z)[126];np.testing.assert_allclose(items[0][5],expected,rtol=1e-12,atol=1e-14)
 wrong=a.past_profiles(z[::2])[63];assert not np.allclose(expected,wrong)


def test_future_values_and_rows_do_not_change_mature_day_features():
 p,rvi,tickers=sample();cut=rvi.index[65];first=a.prepared(p,rvi,tickers)
 changed=p.copy();changed.loc[changed.timestamp.dt.normalize()>=cut,'r']*=4.;other=rvi.copy();other.loc[other.index>=cut]*=7.
 for n in a.RULES:
  expected=a.daily(first,n);expected=expected.loc[expected.date<cut].reset_index(drop=True);assert expected[['E1','E2','E3']].to_numpy().max()>0
  for pp,rr in [(changed,other),(p.loc[p.timestamp.dt.normalize()<cut],rvi.loc[rvi.index<cut])]:
   actual=a.daily(a.prepared(pp,rr,tickers),n);actual=actual.loc[actual.date<cut].reset_index(drop=True);pd.testing.assert_frame_equal(expected,actual,check_exact=True)


def test_missing_or_zero_W_and_zero_V_days_and_raw_calendar():
 p,rvi,tickers=sample();rvi.iloc[2]=100.;p.loc[p.timestamp.dt.normalize().eq(rvi.index[3]),'r']=0.;items=a.prepared(p,rvi,tickers)
 assert items[0][0]==rvi.index[65]


def test_query_strict_disjoint_windows_age_and_outer_maturity():
 dates=pd.date_range('2000-01-01',periods=70);data=pd.DataFrame(dict(ticker=['A']*70,date=dates,Cday=[1.]*70,E1=np.arange(70.),E2=[2.]*70,E3=[3.]*70));query=pd.DataFrame(dict(ticker=['A']*4,date=[dates[64],dates[65],dates[-1]+pd.Timedelta(days=7),dates[-1]+pd.Timedelta(days=8)]))
 x,observed=a.previous.query_features(query,data,2);np.testing.assert_array_equal(x[0],0.);assert observed[1]==dates[64].to_datetime64();expected=(np.mean([63.,64.])-np.arange(63.).mean())/(np.mean([63.,64.])+np.arange(63.).mean()+1);assert x[1,0]==expected;assert np.any(x[2]!=0);np.testing.assert_array_equal(x[3],0.)
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.random.default_rng(42).normal(size=(8,3));mut=p.copy();cut=pd.Timestamp('2000-01-05');mut.loc[mut.tp>=cut,'rv']=1e10;mask=p.date<=cut
 for k in (5,22,63):
  for lhs,rhs in zip(a.source.slopes.regression(p,X,k),a.source.slopes.regression(mut,X,k)):np.testing.assert_array_equal(lhs[mask],rhs[mask])
