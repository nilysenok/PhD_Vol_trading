from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked474',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi474_476.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=[f'T{i:02}' for i in range(17)]

def sample(i=21,j=21):
 r=np.full((17,51),.01);r[0,i]=.5;r[1,i]=-.5;z=np.full(50,.01);z[j-1]=.5
 return r,9*a.previous.variance(r),z,float(a.variance50(z[None,:])[0])

def test_mapping_day_boundaries_and_bar_zero():
 expected={474:(1,50,0,49),475:(2,50,0,48),476:(1,49,1,49)}
 for n,ends in expected.items():
  i,j=a.mapping(n);assert (i[0],i[-1],j[0],j[-1])==ends
 r,L,z,W=sample(1,50);np.testing.assert_array_equal(a.moments(r,L,z,W,475)[:,1:],0.)
 r,L,z,W=sample(50,1);np.testing.assert_array_equal(a.moments(r,L,z,W,476)[:,1:],0.)
 r,L,z,W=sample(0,1)
 for n in (474,475,476):np.testing.assert_array_equal(a.moments(r,L,z,W,n)[:,1:],0.)


def test_artificial_index_leads_and_stock_leads():
 for j,active in [(20,475),(21,474),(22,476)]:
  r,L,z,W=sample(21,j)
  for n in (474,475,476):
   q=a.moments(r,L,z,W,n)
   if n==active:assert q[0,2]>0 and q[1,1]>0 and (q[:2,3]>0).all()
   else:np.testing.assert_array_equal(q[:,1:],0.)


def test_common_sign_reflection_overlap_and_absolute_threshold():
 for n in (474,475,476):
  i,j=a.mapping(n);r,L,z,W=sample(int(i[15]),int(j[15]+1));q=a.moments(r,L,z,W,n)
  np.testing.assert_array_equal(q,a.moments(-r,L,-z,W,n))
  reflected=a.moments(r,L,-z,W,n);np.testing.assert_array_equal(reflected[:,1],q[:,2]);np.testing.assert_array_equal(reflected[:,2],q[:,1]);np.testing.assert_array_equal(reflected[:,3],q[:,3])
  np.testing.assert_array_equal(q[:2,3],q[:2,1]+q[:2,2])
 r,L,z,W=sample();z[:]=0.;z[20]=1.;L=np.ones(17);r[:]=.5;r[:2,21]=2.
 np.testing.assert_array_equal(a.moments(r,L,z,1/9,474)[:,1:],0.)
 z[20]=np.nextafter(1.,2.);assert a.moments(r,L,z,1/9,474)[0,2]>0


def stock_frame(r,day):return pd.concat([pd.DataFrame(dict(ticker=t,timestamp=pd.date_range(pd.Timestamp(day)+pd.Timedelta(hours=10),periods=51,freq='10min'),r=r[i])) for i,t in enumerate(U)],ignore_index=True)
def prices(z):return 100*np.exp(np.r_[0.,np.cumsum(z)])

def test_full_daily_no_cross_day_and_zero_W_or_V():
 r,L,z,W=sample(1,50);normal=np.full((17,51),.01);zbase=np.full(50,.01)
 #RVI end-of-day impulse cannot match next day's first stock impulse in475.
 stocks=pd.concat([stock_frame(normal,'2019-01-01'),stock_frame(r,'2019-01-02')],ignore_index=True)
 grid=pd.DataFrame([prices(z),1000*prices(zbase)],index=pd.to_datetime(['2019-01-01','2019-01-02']))
 q=a.daily(stocks,grid,475,U);assert len(q)==34;np.testing.assert_array_equal(q[['E1','E2','E3']],0.)
 flat=pd.DataFrame([np.full(51,100.)],index=pd.to_datetime(['2019-01-01']));assert a.daily(stock_frame(r,'2019-01-01'),flat,474,U).empty
 r[:]=0.;grid=pd.DataFrame([prices(z)],index=pd.to_datetime(['2019-01-01']));assert a.daily(stock_frame(r,'2019-01-01'),grid,474,U).empty


def test_disjoint_windows_means_and_long_C_only():
 long=np.tile([2.,1.,2.,3.],(63,1));short=np.tile([6.,4.,5.,6.],(5,1));expected=[3/7,1/3,3/11]
 np.testing.assert_allclose(a.contrast(short,long),expected,rtol=1e-12,atol=1e-14)
 days=pd.date_range('2019-01-01',periods=68);p=pd.DataFrame(np.vstack([long,short]),columns=['Cday','E1','E2','E3']).assign(ticker='A',date=days);q=pd.DataFrame(dict(ticker=['A','A'],date=[days[-1],days[-1]+pd.Timedelta(days=1)]));x,d=a.query_features(q,p,5);np.testing.assert_array_equal(x[0],0.);assert pd.isna(d[0]);np.testing.assert_allclose(x[1],expected,rtol=1e-12,atol=1e-14)
 np.testing.assert_array_equal(a.contrast(np.zeros((5,4)),np.zeros((63,4))),0.)


def test_future_and_freshness_boundary():
 days=pd.date_range('2019-01-01',periods=90);i=np.arange(90);p=pd.DataFrame(dict(ticker='A',date=days,Cday=i+1.,E1=i%4,E2=i%5,E3=i%6));cut=days[80];other=p.copy();other.loc[other.date.ge(cut),['Cday','E1','E2','E3']]*=1000
 q=pd.DataFrame(dict(ticker=['A'],date=[cut]));x,d=a.query_features(q,p,5);y,e=a.query_features(q,other,5);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e);assert np.any(x!=0)
 latest=days[-1];q=pd.DataFrame(dict(ticker=['A','A'],date=[latest+pd.Timedelta(days=7),latest+pd.Timedelta(days=8)]));x,d=a.query_features(q,p,5);assert np.any(x[0]!=0);np.testing.assert_array_equal(x[1],0.);assert d[0]==d[1]==np.datetime64(latest)


def test_slopes_strict_maturity():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);other=p.copy();cut=pd.Timestamp('2000-01-05');other.loc[other.tp.ge(cut),'rv']=1e10
 for k in (5,22,63):
  for x,y in zip(a.source.slopes.regression(p,X,k),a.source.slopes.regression(other,X,k)):np.testing.assert_array_equal(x[p.date.le(cut)],y[p.date.le(cut)])
