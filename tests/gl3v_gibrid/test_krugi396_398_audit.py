from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('checked396',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi396_398.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def prices():
 p=pd.DataFrame(dict(timestamp=pd.date_range('2014-01-01 10:00',periods=51,freq='10min'),open=np.full(51,100.),close=np.r_[np.full(17,101.),np.full(34,100.)],high=np.r_[np.full(17,102.),np.full(17,100.),np.full(17,101.)],low=np.r_[np.full(17,99.),np.full(17,100.),np.full(17,99.)]))
 return p


def test_exact_indicator_definitions_bounds_and_frequency():
 p=prices();q=a.indicators(p,'A');np.testing.assert_array_equal(q.F,np.r_[np.zeros(17),np.ones(17),np.zeros(17)]);np.testing.assert_array_equal(q.R,np.r_[np.zeros(34),np.ones(17)])
 z=a.daily(q,396,['A']);np.testing.assert_allclose(z[['x1','x2','x3']],[ [1/3,1/3,1.] ])
 for col,value in [('low',101.),('high',99.),('close',103.)]:
  bad=p.copy();bad.loc[0,col]=value
  with pytest.raises(AssertionError):a.indicators(bad,'A')


def test_permutation_excess_counts_order_and_zero_one():
 k=10;clump=np.r_[np.ones(k),np.zeros(51-k)];spread=np.zeros(51);spread[::5][:k]=1.
 v=np.array([clump,spread,np.zeros(51),np.ones(51)]);q=a.permutation_excess(v);base=k*(k-1)/(51*50)
 np.testing.assert_allclose(q[:2],[9/50-base,-base]);np.testing.assert_array_equal(q[2:],0.);assert q[0]>q[1]
 #Averaging all51 circular placements of two adjacent/nonadjacent ones is not a random permutation;
 #the exact random-permutation neighbor expectation is verified by all C(51,2) positions.
 sums=[]
 for i in range(51):
  for j in range(i+1,51):
   x=np.zeros(51);x[[i,j]]=1.;sums.append(a.permutation_excess(x[None,:])[0])
 np.testing.assert_allclose(np.mean(sums),0.,atol=1e-16)


def frame(count):return pd.concat([a.indicators(prices(),str(j)) for j in range(count)],ignore_index=True)


def test_complete_own_grid_no_filling_and_other_bar_admission():
 p=frame(17);universe=[str(j) for j in range(17)]
 for j in range(1,6):p=p.loc[~(p.ticker.eq(str(j))&p.timestamp.eq(prices().timestamp.iloc[j]))]
 q=a.daily(p,398,universe);assert '0' in set(q.ticker)
 assert all(str(j) not in set(q.ticker) for j in range(1,6))
 p=p.loc[~(p.ticker.eq('0')&p.timestamp.eq(prices().timestamp.iloc[10]))]
 for n in (396,397,398):assert '0' not in set(a.daily(p,n,universe).ticker)


def test_398_excludes_self_and_requires_twelve_others_each_bar():
 p=frame(13);universe=[str(j) for j in range(13)]
 q=a.daily(p,398,universe);np.testing.assert_array_equal(q[['x1','x2','x3']],0.)
 changed=p.copy();changed.loc[changed.ticker.eq('0'),['F','R','Z']]=[0.,0.,0.]
 got=a.daily(changed,398,universe).set_index('ticker').loc['0',['x1','x2','x3']].to_numpy(float)
 expected=-p.loc[p.ticker.eq('1'),['F','R','Z']].mean().to_numpy();np.testing.assert_allclose(got,expected)
 bad=p.loc[~(p.ticker.eq('1')&p.timestamp.eq(prices().timestamp.iloc[0]))]
 assert '0' not in set(a.daily(bad,398,universe).ticker)


def test_centering_63_strictly_previous_days_and_future_invariance():
 days=pd.date_range('2014-01-01',periods=70);p=pd.DataFrame(dict(ticker=['A']*70,date=days,x1=np.arange(70.),x2=np.arange(70.)*2,x3=np.arange(70.)*-1))
 got=a.centered(p);assert len(got)==7 and got.date.iloc[0]==days[63];np.testing.assert_allclose(got.iloc[0][['x1','x2','x3']].to_numpy(float),[32.,64.,-32.])
 changed=p.copy();changed.loc[changed.date>=days[66],['x1','x2','x3']]=1000.
 pd.testing.assert_frame_equal(got.loc[got.date<days[66]].reset_index(drop=True),a.centered(changed).loc[lambda z:z.date<days[66]].reset_index(drop=True),check_exact=True)


def test_features_h_warmup_stale_source_and_query_day_excluded():
 p=pd.DataFrame(dict(ticker=['A','A'],date=pd.to_datetime(['2014-01-01','2014-01-02']),x1=[.2,.4],x2=[.3,.5],x3=[.4,.6]));query=pd.DataFrame(dict(ticker=['A']*4,date=pd.to_datetime(['2014-01-01','2014-01-02','2014-01-03','2014-01-10'])))
 x,d=a.old.features(query,p,2);np.testing.assert_array_equal(x[[0,1,3]],0.);np.testing.assert_allclose(x[2],[.3,.4,.5]);assert pd.isna(d[0]) and d[3]==np.datetime64('2014-01-02')


def test_future_raw_bars_and_mature_targets_are_excluded():
 p=frame(13);blocks=[]
 for day in range(68):
  b=p.copy();b.timestamp+=pd.Timedelta(days=day)
  if day%2:b[['F','R','Z']]=[0.,0.,0.]
  own=b.ticker.eq('0')
  if day%3==0:b.loc[own,['F','R','Z']]=p.loc[p.ticker.eq('0'),['F','R','Z']].to_numpy()
  elif day%3==1:b.loc[own,['F','R','Z']]=[0.,0.,0.]
  else:
   alternate=(np.arange(51)%2==0).astype(float);b.loc[own,['F','R','Z']]=np.column_stack([alternate,np.zeros(51),alternate])
  blocks.append(b)
 p=pd.concat(blocks,ignore_index=True);cut=pd.Timestamp('2014-03-08');query=pd.DataFrame(dict(ticker=['0'],date=[cut]));changed=p.copy();changed.loc[changed.timestamp.ge(cut),['F','R','Z']]=[1.,0.,1.]
 for n in (396,397,398):
  x,d=a.old.features(query,a.centered(a.daily(p,n,[str(j) for j in range(13)])),1);y,e=a.old.features(query,a.centered(a.daily(changed,n,[str(j) for j in range(13)])),1);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e);assert np.any(x!=0),n
 h=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);other=h.copy();cut=pd.Timestamp('2000-01-05');other.loc[other.tp.ge(cut),'rv']=1e10;mask=h.date.le(cut)
 for k in (5,22,63):
  first=a.slopes.regression(h,X,k);second=a.slopes.regression(other,X,k)
  for x,y in zip(first,second):np.testing.assert_array_equal(x[mask],y[mask])
