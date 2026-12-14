from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked489',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi489_491.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def sample(days=70,stocks=13):
 dates=pd.date_range('2000-01-01',periods=days);tickers=[f'T{j:02}' for j in range(stocks)];rows=[];prices=[]
 for date in dates:
  z=np.full(50,.1);z[:2]=0.;z[2]=2.;z[10]=-2.;prices.append(100*np.exp(np.r_[0.,np.cumsum(z)]))
  for j,ticker in enumerate(tickers):
   r=np.full(51,.1)
   if j<2:r[3]=(-1 if j==0 else 1)*3.;r[11]=(1 if j==0 else -1)*3.
   rows.extend((ticker,date+pd.Timedelta(minutes=600+10*i),v) for i,v in enumerate(r))
 return pd.DataFrame(rows,columns=['ticker','timestamp','r']),pd.DataFrame(prices,index=dates),tickers


def test_exact_duration_counts_first_bar_mild_reset_and_day_reset():
 z=np.full(50,.1);z[:7]=[0.,0.,2.,0.,0.,.01,-2.];d=a.durations(z);np.testing.assert_array_equal(d[:8],[0,1,2,0,1,2,0,0])
 np.testing.assert_array_equal(a.durations(np.zeros(50)),np.arange(50));assert a.durations(np.full(50,.1))[0]==0


def test_weights_and_energy_partition_before_contrast_C_not_summed():
 r=np.full((13,51),.1);r[0,[3,11]]=[-3.,3.];r[1,[3,11]]=[3.,-3.];z=np.full(50,.1);z[:2]=0.;z[2]=2.;z[10]=-2.;L=np.ones(13);W=1/9
 first=a.moments(r,L,z,W,489);second=a.moments(r,L,z,W,490);scaled=a.moments(r,L,z,W,491);base=a.previous.moments(r,L,z,W,474)
 np.testing.assert_array_equal(first[:,0],base[:,0]);np.testing.assert_array_equal(second[:,0],base[:,0]);np.testing.assert_allclose(first[:,1:]+second[:,1:],base[:,1:],rtol=1e-12,atol=1e-14)
 assert first[0,1]==8 and second[0,1]==8;np.testing.assert_allclose(scaled[0,1],8+8/3,rtol=1e-12,atol=1e-14)
 np.testing.assert_array_equal(a.duration_weight(np.array([0,1,2]),489),[1.,0.,0.]);np.testing.assert_array_equal(a.duration_weight(np.array([0,1,2]),490),[0.,1.,1.])


def test_no_pause_equals_control_and_resumption_zero():
 r=np.full((13,51),.1);r[:2,10]=[-3.,3.];z=np.full(50,.1);z[9]=2.;L=np.ones(13);W=1/9;base=a.previous.moments(r,L,z,W,474)
 np.testing.assert_array_equal(a.moments(r,L,z,W,489),base);np.testing.assert_array_equal(a.moments(r,L,z,W,491),base);np.testing.assert_array_equal(a.moments(r,L,z,W,490)[:,1:],0.)


def test_scale_sign_strict_threshold_shared_and_no_bar0():
 r=np.full((13,51),.1);r[0,10]=-2.;r[1,10]=2.;r[2,0]=20.;z=np.full(50,.1);z[9]=2.;L=np.ones(13);W=1/9
 for n in a.RULES:
  value=a.moments(r,L,z,W,n);np.testing.assert_allclose(a.moments(r*3,L*9,z*2,W*4,n),value*9,rtol=1e-12,atol=1e-14);np.testing.assert_array_equal(a.moments(-r,L,-z,W,n),value);np.testing.assert_array_equal(value[2,1:],0.)
  q=r.copy();q[1,10]=1.;np.testing.assert_array_equal(a.moments(q,L,z,W,n)[:,3],0.)
 z[9]=1.;np.testing.assert_array_equal(a.moments(r,L,z,W,489)[:,1:],0.)


def test_daily_full_days_min13_VW_positive_and_same_calendar():
 p,rvi,tickers=sample(4);rvi.iloc[1]=100.;p.loc[p.timestamp.dt.normalize().eq(rvi.index[2]),'r']=0.
 for n in a.RULES:
  out=a.daily(p,rvi,n,tickers);assert set(out.date)=={rvi.index[0],rvi.index[3]};assert len(out)==26
  assert a.daily(p.loc[p.ticker.isin(tickers[:12])],rvi,n,tickers).empty
 missing=p.loc[~(p.ticker.eq(tickers[0])&p.timestamp.eq(rvi.index[0]+pd.Timedelta(minutes=600)))];assert a.daily(missing,rvi,489,tickers).date.min()==rvi.index[3]


def test_daily_future_mutation_and_removal_with_nonzero_history():
 p,rvi,tickers=sample();cut=rvi.index[67];changed=p.copy();changed.loc[changed.timestamp.dt.normalize()>=cut,'r']*=4.;other=rvi.copy();other.loc[other.index>=cut,other.columns[10:]]*=7.
 for n in a.RULES:
  expected=a.daily(p,rvi,n,tickers);before=expected.loc[expected.date<cut].reset_index(drop=True);assert before[['E1','E2','E3']].to_numpy().max()>0
  for pp,rr in [(changed,other),(p.loc[p.timestamp.dt.normalize()<cut],rvi.loc[rvi.index<cut])]:
   actual=a.daily(pp,rr,n,tickers);pd.testing.assert_frame_equal(before,actual.loc[actual.date<cut].reset_index(drop=True),check_exact=True)


def test_source_date_disjoint_windows_and_seven_day_freshness():
 dates=pd.date_range('2000-01-01',periods=70);data=pd.DataFrame(dict(ticker=['A']*70,date=dates,Cday=[1.]*70,E1=np.arange(70.),E2=[2.]*70,E3=[3.]*70));query=pd.DataFrame(dict(ticker=['A']*4,date=[dates[64],dates[65],dates[-1]+pd.Timedelta(days=7),dates[-1]+pd.Timedelta(days=8)]))
 x,observed=a.previous.query_features(query,data,2);np.testing.assert_array_equal(x[0],0.);assert observed[1]==dates[64].to_datetime64();expected=(np.mean([63.,64.])-np.arange(63.).mean())/(np.mean([63.,64.])+np.arange(63.).mean()+1);assert x[1,0]==expected;assert np.any(x[2]!=0);np.testing.assert_array_equal(x[3],0.)


def test_outer165_maturity_before_current_query():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.random.default_rng(42).normal(size=(8,3));mut=p.copy();cut=pd.Timestamp('2000-01-05');mut.loc[mut.tp>=cut,'rv']=1e10;mask=p.date<=cut
 for k in (5,22,63):
  for lhs,rhs in zip(a.source.slopes.regression(p,X,k),a.source.slopes.regression(mut,X,k)):np.testing.assert_array_equal(lhs[mask],rhs[mask])
