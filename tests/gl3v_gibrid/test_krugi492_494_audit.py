from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('checked492',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi492_494.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=[f'T{i:02}' for i in range(17)]

def test_exact_ohlc_flat_and_roundtrip():
 p=pd.DataFrame(dict(timestamp=pd.date_range('2019-01-01 10:00',periods=3,freq='10min'),open=[100.,100.,100.],close=[100.,100.,101.],high=[100.,102.,102.],low=[100.,99.,99.]))
 q=a.annotate(p,'A');np.testing.assert_array_equal(q.F,[1.,0.,0.]);np.testing.assert_array_equal(q.Q,[0.,1.,0.])
 bad=p.copy();bad.loc[0,'close']=101.
 with pytest.raises(AssertionError):a.annotate(bad,'A')


def test_every_consecutive_pause_counts_and_forward_response():
 r=np.zeros((1,51));r[0,3]=2.;r[0,4]=-1.;m=np.zeros_like(r);m[0,1]=3.;m[0,2]=4.;flag=np.zeros_like(r,dtype=bool);flag[0,1:3]=True
 np.testing.assert_array_equal(a.moments(r,m,flag,492),np.array([[25.,16.,4.]])/30)
 np.testing.assert_array_equal(a.moments(r,m,flag,493),np.array([[25.,0.,0.]])/30)
 np.testing.assert_array_equal(a.moments(r,m,flag,494),a.moments(r,m,flag,492))
 np.testing.assert_array_equal(a.moments(np.zeros_like(r),np.zeros_like(r),np.ones_like(flag),492),0.)


def test_time_sign_reflection_and_edges_no_wrap():
 r=np.zeros((1,51));r[0,1]=2.;r[0,49]=3.;m=np.zeros_like(r);m[0,0]=4.;m[0,50]=5.;flag=np.zeros_like(r,dtype=bool);flag[0,[0,50]]=True
 np.testing.assert_array_equal(a.moments(r,m,flag,492),np.array([[16.,16.,4.]])/54)
 np.testing.assert_array_equal(a.moments(r,m,flag,493),np.array([[25.,30.,9.]])/54)
 np.testing.assert_array_equal(a.moments(-r[:,::-1],-m[:,::-1],flag[:,::-1],492),a.moments(r,m,flag,493))
 for n in (492,493,494):
  q=a.moments(r,m,flag,n);np.testing.assert_array_equal(q,a.moments(-r,-m,flag,n));ref=a.moments(r,-m,flag,n);np.testing.assert_array_equal(ref,q*np.array([1.,-1.,1.]))


def basic_frame(count=17):
 times=pd.date_range('2019-01-01 10:00',periods=51,freq='10min');return pd.concat([pd.DataFrame(dict(ticker=U[j],timestamp=times,r=np.full(51,j/16.),F=np.zeros(51),Q=np.zeros(51))) for j in range(count)],ignore_index=True)

def test_market_excludes_self_and_partial_neighbors_are_allowed():
 p=basic_frame();table=p.pivot(index='timestamp',columns='ticker',values='r');before=a.market(table,U[0]);other=table.copy();other[U[0]]=1e12;pd.testing.assert_series_equal(before,a.market(other,U[0]),check_exact=True)
 times=pd.date_range('2019-01-01 10:00',periods=51,freq='10min')
 for j in range(1,6):p=p.loc[~(p.ticker.eq(U[j])&p.timestamp.eq(times[j]))]
 q=a.daily(p,492,U);assert U[0] in set(q.ticker) and len(q)==12 #Only12 fully observed stocks, but >=12 other available each bar.
 for j in range(1,5):p=p.loc[~(p.ticker.eq(U[j])&p.timestamp.eq(times[10]))]
 assert U[0] in set(a.daily(p,492,U).ticker)
 p=p.loc[~(p.ticker.eq(U[5])&p.timestamp.eq(times[10]))];assert U[0] not in set(a.daily(p,492,U).ticker)


def test_flat_vs_roundtrip_daily_flags_and_zero_energy_kept():
 p=basic_frame(13);p['r']=0.;p['F']=1.;q=a.daily(p,492,U[:13]);assert len(q)==13;np.testing.assert_array_equal(q[['x1','x2','x3']],0.)
 times=pd.date_range('2019-01-01 10:00',periods=51,freq='10min');p['F']=0.
 p.loc[p.ticker.ne(U[0])&p.timestamp.eq(times[1]),'r']=3.;p.loc[p.ticker.ne(U[0])&p.timestamp.eq(times[2]),'r']=4.;p.loc[p.ticker.eq(U[0])&p.timestamp.eq(times[3]),'r']=2.
 p.loc[p.ticker.eq(U[0])&p.timestamp.eq(times[1]),'F']=1.;p.loc[p.ticker.eq(U[0])&p.timestamp.eq(times[2]),'Q']=1.
 forward=a.daily(p,492,U[:13]).set_index('ticker').loc[U[0]];turn=a.daily(p,494,U[:13]).set_index('ticker').loc[U[0]]
 assert forward.x3==0. and turn.x3>0 and forward.x1!=turn.x1


def test_centering63_query_warmup_and_freshness():
 days=pd.date_range('2019-01-01',periods=70);data=pd.DataFrame(dict(ticker='A',date=days,x1=np.arange(70.),x2=-np.arange(70.),x3=np.arange(70.)**2));center=a.centered(data);assert center.date.iloc[0]==days[63]
 np.testing.assert_array_equal(center.iloc[0][['x1','x2','x3']].to_numpy(float),[32.,-32.,63**2-31**2])
 query=pd.DataFrame(dict(ticker=['A']*4,date=[days[63],days[64],days[-1]+pd.Timedelta(days=7),days[-1]+pd.Timedelta(days=8)]));x,d=a.old.features(query,center,2)
 assert pd.isna(d[0]);np.testing.assert_array_equal(x[:2],0.);assert d[1]==np.datetime64(days[63]);assert np.any(x[2]!=0);np.testing.assert_array_equal(x[3],0.);assert d[2]==d[3]==np.datetime64(days[-1])


def test_full_pipeline_future_bars_cannot_change_past():
 template=basic_frame(13);times=template.timestamp.unique();blocks=[]
 for day in range(72):
  p=template.copy();p.timestamp+=pd.Timedelta(days=day);p['r']=0.;p['F']=1.;p['Q']=0.
  minute=(p.timestamp-p.timestamp.dt.normalize()).dt.total_seconds()/60
  p.loc[p.ticker.ne(U[0])&minute.eq(610),'r']=3.+day/64.;p.loc[p.ticker.ne(U[0])&minute.eq(620),'r']=4.-day/128.
  p.loc[p.ticker.eq(U[0])&minute.eq(630),'r']=1.+day/16.;p.loc[p.r.ne(0),'F']=0.
  p.loc[p.ticker.eq(U[0])&minute.eq(620),['F','Q']]=[0.,1.];blocks.append(p)
 raw=pd.concat(blocks,ignore_index=True);cut=pd.Timestamp('2019-03-11');changed=raw.copy();future=changed.timestamp.ge(cut);changed.loc[future,'r']*=1000
 query=pd.DataFrame(dict(ticker=[U[0]],date=[cut]))
 for n in (492,493,494):
  x,d=a.old.features(query,a.centered(a.daily(raw,n,U[:13])),2);y,e=a.old.features(query,a.centered(a.daily(changed,n,U[:13])),2);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e);assert np.any(x!=0),n


def test_slopes_strict_maturity():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);other=p.copy();cut=pd.Timestamp('2000-01-05');other.loc[other.tp.ge(cut),'rv']=1e10
 for k in (5,22,63):
  for x,y in zip(a.slopes.regression(p,X,k),a.slopes.regression(other,X,k)):np.testing.assert_array_equal(x[p.date.le(cut)],y[p.date.le(cut)])
