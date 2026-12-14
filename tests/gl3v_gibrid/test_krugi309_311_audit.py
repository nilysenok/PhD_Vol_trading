"""Shift direction, leave-own-out coverage, same-day pairs and full windows."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit309',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi309_311.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=tuple(['A']+[f'B{i}' for i in range(12)])

def source():
 t=pd.date_range('2020-01-01 10:00',periods=30,freq='10min');market=np.sin(np.arange(30)*1.3)+.2
 rows=[]
 for ticker in U:
  value=np.r_[0,market[:-1]] if ticker=='A' else market
  for date,r in zip(t,value):rows.append(dict(ticker=ticker,timestamp=date,r=r))
 return pd.DataFrame(rows)

def test_lead_lag_market_at_t_plus_j():
 p=source();lag=a.daily_correlations(p,-10,U).set_index('ticker')
 np.testing.assert_allclose(lag.loc['A','value'],1.,atol=1e-15);assert lag.loc['A','pairs']==29
 current=a.daily_correlations(p,0,U).set_index('ticker');assert current.loc['A','value']<.9

def test_market_excludes_own_and_requires_twelve_other_returns():
 p=source();market=np.sin(np.arange(30)*1.3)+.2;p.loc[p.ticker.eq('A'),'r']=-1000*market
 x=a.daily_correlations(p,0,U).set_index('ticker');np.testing.assert_allclose(x.loc['A','value'],-1.,atol=1e-14)
 small=p.loc[p.ticker.ne('B11')];assert a.daily_correlations(small,0,U).empty

def test_no_cross_day_pair_and_missing_own_market_time_is_allowed():
 dates=pd.to_datetime(['2020-01-01 23:50','2020-01-02 00:00'])
 table=pd.DataFrame(np.ones((2,13)),index=dates,columns=U)
 assert a.pair_series(table,'A',10).empty
 table=source().pivot(index='timestamp',columns='ticker',values='r').reindex(columns=U)
 table.loc[table.index[0],'A']=np.nan
 paired=a.pair_series(table,'A',-10);assert len(paired)==29

def test_minimum_twenty_four_and_zero_norm():
 p=source();assert a.daily_correlations(p.loc[p.timestamp.lt('2020-01-01 14:00')],-10,U).empty
 p.r=0.;assert a.daily_correlations(p,0,U).empty

def test_strict_previous_valid_sessions_and_full_window():
 hist=pd.DataFrame({'ticker':['A']*6,'date':pd.date_range('2020-01-01',periods=6,freq='7D'),'value':np.arange(1.,7.)})
 q=pd.DataFrame({'ticker':['A','A','A'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-02-05'])})
 x=a.features(hist,q);np.testing.assert_array_equal(x[0],np.zeros(3));np.testing.assert_array_equal(x[1],[1,0,0]);np.testing.assert_array_equal(x[2],[5,3,0])
 np.testing.assert_array_equal(x,a.features(hist.iloc[:5],q))
