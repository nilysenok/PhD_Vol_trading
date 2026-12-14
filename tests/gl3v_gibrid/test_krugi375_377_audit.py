from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('checked375',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi375_377.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def brute(row,b):
 pairs=[(sum(row[i:i+b]),sum(row[i+b:i+2*b])) for i in range(52-2*b)]
 den=sum(A*A+B*B for A,B in pairs)
 return 2*sum(A*B for A,B in pairs)/den if den else 0.


def test_all_overlapping_pairs_and_scale_sign_invariance():
 rng=np.random.default_rng(42);p=rng.normal(size=(5,51));expected=np.array([[brute(row,b) for b in (1,4,16)] for row in p])
 np.testing.assert_allclose(a.persistence(p),expected,rtol=1e-12,atol=1e-14)
 for scale in [1e-5,1000.,-2.]:np.testing.assert_allclose(a.persistence(p*scale),expected,rtol=1e-12,atol=1e-14)


def test_constant_rebound_zero_and_reversal():
 p=np.array([np.ones(51),(-1.)**np.arange(51),np.r_[np.ones(25),-np.ones(26)],np.zeros(51)])
 x=a.persistence(p);np.testing.assert_allclose(x[0],1.);assert x[1,0]==-1.
 np.testing.assert_array_equal(x[1,1:],0.);np.testing.assert_array_equal(x[3],0.)
 assert x[2,2]<x[2,0]


def raw(tickers=17):
 rows=[]
 for j in range(tickers):
  for i,t in enumerate(pd.date_range('2014-01-01 10:00',periods=51,freq='10min')):rows.append(dict(ticker=str(j),timestamp=t,r=(j+1)*np.sin((i+1)/7)*.001))
 return pd.DataFrame(rows)


def test_complete_grid_is_specific_to_selected_series():
 p=raw();p=p.loc[~(p.ticker.eq('0')&p.timestamp.eq(pd.Timestamp('2014-01-01 12:00')))]
 universe=[str(j) for j in range(17)]
 assert '0' not in set(a.daily(p,375,universe).ticker)
 assert '0' in set(a.daily(p,376,universe).ticker)
 assert '0' not in set(a.daily(p,377,universe).ticker)


def test_other_mean_excludes_self_and_requires_twelve():
 p=raw(13);universe=[str(j) for j in range(13)]
 before=a.daily(p,376,universe).set_index('ticker').loc['0',['x1','x2','x3']].to_numpy(float)
 q=p.copy();q.loc[q.ticker.eq('0'),'r']*=4.
 after=a.daily(q,376,universe).set_index('ticker').loc['0',['x1','x2','x3']].to_numpy(float)
 np.testing.assert_allclose(before,after,rtol=1e-12,atol=1e-14)
 assert a.daily(raw(12),376,[str(j) for j in range(12)]).empty


def test_features_strict_date_cold_start_and_stale_source_preserved():
 p=pd.DataFrame(dict(ticker=['A','A'],date=pd.to_datetime(['2014-01-01','2014-01-02']),x1=[.2,.4],x2=[.3,.5],x3=[.4,.6]))
 q=pd.DataFrame(dict(ticker=['A']*4,date=pd.to_datetime(['2014-01-01','2014-01-02','2014-01-03','2014-01-10'])))
 x,d=a.features(q,p,2);np.testing.assert_array_equal(x[[0,1,3]],0.);np.testing.assert_allclose(x[2],[.3,.4,.5]);assert pd.isna(d[0]) and d[1]==np.datetime64('2014-01-01') and d[3]==np.datetime64('2014-01-02')


def test_future_values_and_future_complete_days_do_not_change_earlier_query():
 p=pd.DataFrame(dict(ticker=['A']*3,date=pd.to_datetime(['2014-01-01','2014-01-02','2014-01-03']),x1=[.2,.4,.1],x2=[.3,.5,.1],x3=[.4,.6,.1]))
 q=pd.DataFrame(dict(ticker=['A']*2,date=pd.to_datetime(['2014-01-02','2014-01-03'])))
 x,d=a.features(q,p,1);changed=p.copy();changed.loc[changed.date.ge('2014-01-03'),['x1','x2','x3']]=-1.
 y,e=a.features(q,changed,1);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)
 cut=p.loc[p.date.lt('2014-01-03')];y,e=a.features(q,cut,1);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)


def test_zero_full_day_retained_and_missing_bar_never_filled():
 p=raw(13);p.r=0.;universe=[str(j) for j in range(13)]
 for n in (375,376,377):
  out=a.daily(p,n,universe);assert len(out)==13;np.testing.assert_array_equal(out[['x1','x2','x3']],0.)
 with pytest.raises(AssertionError):a.daily(pd.concat([p,p.iloc[:1]]),375,universe)


def test_future_raw_bars_and_mature_target_updates():
 p=raw(13);blocks=[]
 for day in range(3):
  block=p.copy();block.timestamp+=pd.Timedelta(days=day);block.r*=day+1;blocks.append(block)
 p=pd.concat(blocks,ignore_index=True);changed=p.copy();cut=pd.Timestamp('2014-01-03');changed.loc[changed.timestamp.ge(cut),'r']*=-50.
 q=pd.DataFrame(dict(ticker=['0','0'],date=pd.to_datetime(['2014-01-02','2014-01-03'])))
 for n in (375,376,377):
  x,d=a.features(q,a.daily(p,n,[str(j) for j in range(13)]),1)
  y,e=a.features(q,a.daily(changed,n,[str(j) for j in range(13)]),1)
  np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e);assert np.any(x!=0)
 #Query has no rv or tp: future labels can enter only through mature history.
 hist=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),**{a.BASE:np.ones(8)}))
 X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);cut=pd.Timestamp('2000-01-05');query=hist.loc[hist.date.le(cut),['ticker','date']];Q=X[:len(query)]
 future=hist.tp.ge(cut);modified=hist.copy();modified.loc[future,'rv']=1e9;changed_X=X.copy();changed_X[future]=50.
 for k in (5,22,63):
  first=a.core.regression(hist,X,query,Q,k);second=a.core.regression(modified,changed_X,query,Q,k)
  for x,y in zip(first,second):np.testing.assert_array_equal(x,y)


def test_extra_off_grid_bar_is_rejected_not_silently_discarded():
 p=raw(13);q=p.iloc[:1].copy();q.timestamp=pd.Timestamp('2014-01-01 10:05')
 with pytest.raises(AssertionError):a.daily(pd.concat([p,q]),375,[str(j) for j in range(13)])
