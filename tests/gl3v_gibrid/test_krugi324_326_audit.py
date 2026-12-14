from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit324',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi324_326.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def data():
 dates=pd.bdate_range('2020-01-01',periods=30)
 rows=[]
 for i,d in enumerate(dates):
  for j in range(17):rows.append(dict(ticker=str(j),date=d,rv=np.exp(j/20+i*j/1000)))
 daily=pd.DataFrame({'r':np.exp(np.arange(30)/10+1)},index=dates)
 return pd.DataFrame(rows),daily


def test_previous22_excludes_current_and_individual_median():
 raw,daily=data();history=a.common_history(raw,daily);d=history['dates'][22]
 panel=raw.pivot(index='date',columns='ticker',values='rv');m=panel.median(axis=1)
 y=2*np.log(daily.r)-np.log(m)
 np.testing.assert_allclose(history['u'][22],y.iloc[22]-y.iloc[:22].median())
 q=np.log(panel['0']/m)
 np.testing.assert_allclose(history['q'].loc[d,'0'],q.iloc[22]-q.iloc[:22].median())
 assert not history['good'][:22].any() and history['good'][22]


def test_source_date_preserved_for_stale_and_cold_before_first_is_nat():
 raw,daily=data();history=a.common_history(raw,daily)
 queries=pd.DataFrame({'ticker':['0']*4,'date':[daily.index[0],daily.index[3],daily.index[23],daily.index[-1]+pd.Timedelta(days=8)]})
 for n in (324,325,326):
  x,source=a.features(queries,history,n)
  assert pd.isna(source[0]) and source[1]==daily.index[2] and source[-1]==daily.index[-1]
  np.testing.assert_array_equal(x[[0,1,3]],np.zeros((3,3)));assert np.any(x[2]!=0)


def test_gaps_and_future_changes_and_asymmetric_same_direction():
 raw,daily=data();history=a.common_history(raw,daily)
 query=pd.DataFrame({'ticker':['0'],'date':[daily.index[24]]})
 changed=raw.copy();changed.loc[changed.date.ge(query.date.iloc[0]),'rv']*=1e6
 otherdaily=daily.copy();otherdaily.loc[otherdaily.index>=query.date.iloc[0],'r']*=100
 other=a.common_history(changed,otherdaily)
 for n in (324,325,326):np.testing.assert_array_equal(a.features(query,history,n)[0],a.features(query,other,n)[0])
 gapdate=daily.index[24]+pd.Timedelta(days=15)
 #A common date after a long gap must be invalid even if query itself is fresh.
 dates=pd.DatetimeIndex([*daily.index[:24],gapdate,gapdate+pd.Timedelta(days=1)])
 custom=dict(history);custom['dates']=dates;custom['good']=np.r_[np.zeros(24,bool),False,False]
 custom['u']=np.ones(26);custom['v']=np.ones(26);custom['a']=np.ones(26);custom['q']=history['q'].iloc[:26].copy()
 q=pd.DataFrame({'ticker':['0'],'date':[gapdate+pd.Timedelta(days=2)]})
 np.testing.assert_array_equal(a.features(q,custom,324)[0],np.zeros((1,3)))


def test_actual_common_gaps_and_clipping_after_transform():
 raw,daily=data();mapping={d:d+pd.Timedelta(days=20) for d in daily.index[24:]}
 raw['date']=raw.date.map(lambda d:mapping.get(d,d))
 daily.index=pd.DatetimeIndex([mapping.get(d,d) for d in daily.index])
 gap=a.common_history(raw,daily)
 assert gap['good'][23] and not gap['good'][24] and not gap['good'][25] and gap['good'][26]
 raw,daily=data();h=a.common_history(raw,daily);query=pd.DataFrame({'ticker':['0'],'date':[daily.index[23]]})
 h['u'][22]=1;h['v'][22]=-2;h['a'][22]=5;h['q'].iloc[22,h['q'].columns.get_loc('0')]=20
 np.testing.assert_array_equal(a.features(query,h,324)[0],[[1,-2,2]])
 np.testing.assert_array_equal(a.features(query,h,325)[0],[[1,0,0]])
 np.testing.assert_array_equal(a.features(query,h,326)[0],[[2,-2,2]])
 h['u'][22]=-1
 np.testing.assert_array_equal(a.features(query,h,325)[0],[[0,-1,-2]])


def test_common_calendar_excludes_incomplete_nonpositive_and_absent_rvi():
 raw,daily=data();d=daily.index
 raw=raw.loc[~(raw.date.eq(d[23])&raw.ticker.eq('16'))].copy()
 raw.loc[raw.date.eq(d[24])&raw.ticker.eq('16'),'rv']=0.
 daily=daily.drop(d[25]);h=a.common_history(raw,daily)
 assert all(date not in h['dates'] for date in (d[23],d[24],d[25]))
 query=pd.DataFrame({'ticker':['0'],'date':[d[26]]})
 _,source=a.features(query,h,324)
 assert source[0]==d[22]


def test_slope_maturity_excludes_equal_and_future_targets():
 p=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06']),
 'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-08']),'rv':[3.,4.,5.],'F':[1.]*3})
 x=np.array([[1.,.2,0],[.5,.4,.3],[.2,.3,.5]])
 changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
 xx=x.copy();xx[2:]*=30
 for k in (5,22,63):
  B,beta=a.slopes.regression(p,x,k);other,bb=a.slopes.regression(changed,xx,k)
  assert B[1]!=0
  np.testing.assert_array_equal(B[:2],other[:2]);np.testing.assert_array_equal(beta[:2],bb[:2])
