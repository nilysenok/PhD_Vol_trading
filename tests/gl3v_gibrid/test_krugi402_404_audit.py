from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('checked402',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi402_404.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def brute(r,m,n):
 source=m if n==403 else r;D=[]
 for i in range(3,48):
  before=float(np.median(np.abs(source[i-3:i])));after=float(np.median(np.abs(source[i+1:i+4])));D.append((after-before)/(after+before) if after+before else 0.)
 D=np.array(D)
 if n==404:D=np.array([D[(j+22)%45] for j in range(45)])
 w=r[3:48]**2;w=w/w.sum() if w.sum() else np.zeros(45);q=r[3:48]
 return np.array([sum(w*D*(q<0)),sum(w*D*(q>0)),sum(w*np.abs(D))])


def test_direct_local_medians_all_centers_weights_and_shift():
 rng=np.random.default_rng(42);r=rng.normal(size=(4,51));m=rng.normal(size=(4,51))
 for n in (402,403,404):
  expected=np.array([brute(x,y,n) for x,y in zip(r,m)]);np.testing.assert_allclose(a.response(r,m,n),expected,rtol=1e-12,atol=1e-14)
 D=a.local_difference(r);shift=D[:,(np.arange(45)+22)%45];np.testing.assert_array_equal(np.sort(D,axis=1),np.sort(shift,axis=1));assert np.any(D!=shift)


def test_center_excluded_local_median_and_zero_denominator_weights():
 p=np.ones((1,51));p[0,25]=1e9;D=a.local_difference(p);assert D[0,25-3]==0.
 np.testing.assert_array_equal(a.local_difference(np.zeros((1,51))),0.)
 for n in (402,403,404):np.testing.assert_array_equal(a.response(np.zeros((1,51)),np.ones((1,51)),n),0.)
 #Changing only exterior bars cannot create weights: central45 allzero.
 r=np.zeros((1,51));r[0,:3]=10.;r[0,-3:]=20.;np.testing.assert_array_equal(a.response(r,p,403),0.)


def test_market_local_response_sign_and_absolute_channel():
 r=np.zeros((1,51));r[0,25]=-2.;m=np.ones((1,51));m[0,26:]=3.
 q=a.response(r,m,403);np.testing.assert_allclose(q,[ [.5,0.,.5] ])
 np.testing.assert_allclose(a.response(-r,m,403),[[0.,.5,.5]])
 np.testing.assert_allclose(a.response(r*10,m*10,403),q)


def frame(count):
 p=[]
 for j in range(count):
  days=pd.date_range('2014-01-01 10:00',periods=51,freq='10min');p.append(pd.DataFrame(dict(ticker=str(j),timestamp=days,r=np.sin(np.arange(51)/7)*(j+1)*.001)))
 return pd.concat(p,ignore_index=True)


def test_pair_fullness_for_all_sources_and_others_bar_threshold():
 p=frame(13);universe=[str(j) for j in range(13)]
 for n in (402,403,404):assert len(a.daily(p,n,universe))==13
 bad=p.loc[~(p.ticker.eq('0')&p.timestamp.eq(pd.Timestamp('2014-01-01 12:00')))]
 for n in (402,403,404):
  out=a.daily(bad,n,universe);assert '0' not in set(out.ticker);assert '1' not in set(out.ticker)
 assert a.daily(frame(12),402,[str(j) for j in range(12)]).empty
 with pytest.raises(AssertionError):a.daily(pd.concat([p,p.iloc[:1]]),402,universe)


def test_market_excludes_self_and_other_daily_completeness_not_required():
 p=frame(17);universe=[str(j) for j in range(17)];before=a.daily(p,403,universe).set_index('ticker').loc['0',['x1','x2','x3']].to_numpy(float)
 other=p.copy();other.loc[other.ticker.eq('0'),'r']*=4.;after=a.daily(other,403,universe).set_index('ticker').loc['0',['x1','x2','x3']].to_numpy(float);np.testing.assert_allclose(before,after,rtol=1e-12,atol=1e-14)
 for j in range(1,6):p=p.loc[~(p.ticker.eq(str(j))&p.timestamp.eq(pd.Timestamp('2014-01-01 10:00')+pd.Timedelta(minutes=j*10)))]
 assert '0' in set(a.daily(p,403,universe).ticker)


def test_center63_and_h_staleness_strict_past():
 days=pd.date_range('2014-01-01',periods=70);data=pd.DataFrame(dict(ticker=['A']*70,date=days,x1=np.arange(70.),x2=np.arange(70.)*2,x3=-np.arange(70.)))
 history=a.prior.centered(data);assert history.date.iloc[0]==days[63];np.testing.assert_allclose(history.iloc[0][['x1','x2','x3']].to_numpy(float),[32.,64.,-32.]);q=pd.DataFrame(dict(ticker=['A']*3,date=[days[63],days[65],days[-1]+pd.Timedelta(days=8)]));x,d=a.old.features(q,history,2);np.testing.assert_array_equal(x[[0,2]],0.);assert np.any(x[1]!=0) and pd.isna(d[0]) and d[2]==days[-1]


def test_future_sources_and_target_maturity():
 rng=np.random.default_rng(5);days=pd.date_range('2014-01-01',periods=70);history=pd.DataFrame(rng.normal(size=(70,3)),columns=['x1','x2','x3']).assign(ticker='A',date=days);q=pd.DataFrame(dict(ticker=['A']*2,date=[days[66],days[67]]));cut=days[67];changed=history.copy();changed.loc[changed.date>=cut,['x1','x2','x3']]=100.
 x,d=a.old.features(q,a.prior.centered(history),1);y,e=a.old.features(q,a.prior.centered(changed),1);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e);assert np.any(x!=0)
 #Perturb raw r/m of a future day, not only precomputed indicators.
 raw=frame(13);later=raw.copy();later.timestamp+=pd.Timedelta(days=1);both=pd.concat([raw,later],ignore_index=True);mut=both.copy();mask_future=mut.timestamp.ge('2014-01-02');mut.loc[mask_future,'r']=np.sin(np.arange(mask_future.sum())*.73)*.02
 for n in (402,403,404):
  first=a.daily(both,n,[str(j) for j in range(13)]);second=a.daily(mut,n,[str(j) for j in range(13)]);pd.testing.assert_frame_equal(first.loc[first.date.lt('2014-01-02')].reset_index(drop=True),second.loc[second.date.lt('2014-01-02')].reset_index(drop=True),check_exact=True);assert np.any(first.loc[first.date.ge('2014-01-02'),['x1','x2','x3']].to_numpy()!=second.loc[second.date.ge('2014-01-02'),['x1','x2','x3']].to_numpy()),n
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=rng.normal(size=(8,3));mut=p.copy();cut=pd.Timestamp('2000-01-05');mut.loc[mut.tp.ge(cut),'rv']=1e10;mask=p.date.le(cut)
 for k in (5,22,63):
  for x,y in zip(a.slopes.regression(p,X,k),a.slopes.regression(mut,X,k)):np.testing.assert_array_equal(x[mask],y[mask])
