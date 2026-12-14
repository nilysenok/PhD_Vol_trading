from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('early345',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi345_347_early.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def bars(reverse=False):
 r=np.sqrt(np.arange(1,52))/100
 if reverse:r=r[::-1]
 return pd.DataFrame({'timestamp':pd.date_range('2020-01-01 10:00',periods=51,freq='10min'),'open':100.,'close':100*np.exp(r)})


def test_exact_grid_zero_day_duplicates_and_time_reversal():
 p=bars();q=a.daily(p);reverse=a.daily(bars(True))
 np.testing.assert_allclose(q.center+reverse.center,1.,atol=1e-13)
 np.testing.assert_allclose(q[['width','peak']],reverse[['width','peak']],atol=1e-13)
 assert a.daily(p.iloc[:-1]).empty and a.daily(pd.concat([p,p.iloc[:1]])).empty
 p['close']=p.open;assert a.daily(p).empty


def history():
 rows=[]
 for i,d in enumerate(pd.bdate_range('2020-01-01',periods=90)):
  for j in range(17):rows.append(dict(ticker=str(j),date=d,center=i/100+j/200,width=i/1000+j/300,peak=i*i/10000+j/100))
 return pd.DataFrame(rows)


def test_previous63_and_market_with_min12_and_strict_query():
 raw=history();h=a.centered(raw);dates=sorted(raw.date.unique())
 first=h['center'].loc[h['center'].ticker.eq('0')].iloc[0]
 assert first.date==dates[63]
 expected=raw.loc[raw.ticker.eq('0')&raw.date.eq(dates[63]),'center'].iloc[0]-raw.loc[raw.ticker.eq('0')&raw.date.lt(dates[63]),'center'].median()
 np.testing.assert_allclose(first.market+first.personal,expected)
 query=pd.DataFrame({'ticker':['0','0'],'date':[dates[64],dates[67]]})
 x,source=a.query_features(query,5,345,h)
 np.testing.assert_array_equal(x,np.zeros((2,3)))
 assert source[0]==dates[63] and source[1]==dates[66]
 #A day with11 finite paper deviations cannot be a market observation.
 changed=raw.loc[~(raw.date.eq(dates[80])&raw.ticker.astype(int).ge(11))]
 assert dates[80] not in a.centered(changed)['center'].date.to_numpy()


def test_future_bar_shape_does_not_change_past_features_and_stale_date_kept():
 raw=history();dates=sorted(raw.date.unique());query=pd.DataFrame({'ticker':['0'],'date':[dates[82]]})
 changed=raw.copy();changed.loc[changed.date.ge(dates[82]),['center','width','peak']]*=100
 for n in (345,346,347):
  x,_=a.query_features(query,5,n,a.centered(raw));other,_=a.query_features(query,5,n,a.centered(changed))
  np.testing.assert_array_equal(x,other)
  late=pd.DataFrame({'ticker':['0'],'date':[pd.Timestamp(dates[-1])+pd.Timedelta(days=8)]})
  x,source=a.query_features(late,5,n,a.centered(raw));np.testing.assert_array_equal(x,np.zeros((1,3)));assert source[0]==dates[-1]


def test_both_date_split_and_zero_preserving_standardization():
 p=pd.DataFrame({'date':pd.to_datetime(['2015-12-29','2015-12-30','2016-01-04','2016-12-30']),
 'tp':pd.to_datetime(['2015-12-30','2016-01-04','2016-01-05','2017-01-03'])})
 train,valid=a.split(p,2016);assert len(train)==len(valid)==1
 raw=np.array([[0.,0.,0.],[1.,2.,3.]])
 out=a.standardize(raw,np.array([2.,2.,2.]),np.array([.01,1.,.01]),True)
 np.testing.assert_array_equal(out,[[0.,0.,0.],[-5.,0.,5.]])
 np.testing.assert_array_equal(a.standardize(raw,np.ones(3),np.ones(3),False),np.zeros((2,3)))


def test_actual_future_bars_cannot_change_nonzero_past_shape():
 days=pd.bdate_range('2020-01-01',periods=75);blocks=[]
 for i,date in enumerate(days):
  r=np.sqrt(1+(np.arange(51)-i/3)**2/400)/100
  blocks.append(pd.DataFrame({'timestamp':pd.date_range(date+pd.Timedelta(hours=10),periods=51,freq='10min'),'open':1.,'close':np.exp(r)}))
 raw=pd.concat(blocks,ignore_index=True);changed=raw.copy();future=changed.timestamp.dt.normalize().ge(days[68])
 changed.loc[future,'close']=np.exp(np.arange(future.sum())%51/100)
 def build(data):
  p=a.daily(data).reset_index()
  return a.centered(pd.concat([p.assign(ticker=str(j)) for j in range(12)],ignore_index=True))
 query=pd.DataFrame({'ticker':['0'],'date':[days[68]]})
 x,_=a.query_features(query,5,345,build(raw));xx,_=a.query_features(query,5,345,build(changed))
 assert np.any(x!=0);np.testing.assert_array_equal(x,xx)


def test_slope_strict_maturity_with_nonzero_past_fit():
 path=Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi165_167.py'
 spec=importlib.util.spec_from_file_location('checkedslopes',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 p=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06']),
 'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-08']),'rv':[3.,4.,5.],'F':[1.]*3})
 x=np.array([[1.,0.,0.],[1.,1.,0.],[0.,1.,1.]])
 changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
 xx=x.copy();xx[2:]*=30
 for k in (5,22,63):
  B,beta=m.regression(p,x,k);other,bb=m.regression(changed,xx,k)
  assert B[1]!=0;np.testing.assert_array_equal(B[:2],other[:2]);np.testing.assert_array_equal(beta[:2],bb[:2])
