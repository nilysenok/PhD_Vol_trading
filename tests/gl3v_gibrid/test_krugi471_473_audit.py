"""Independent synchronous RVI category, stock signs and past-only tests."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit471',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi471_473.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def sample():
 r=np.full((3,51),.1);r[0,0]=-4;r[0,7]=-4;r[1,7]=4;r[0,8]=-4;r[1,9]=4;r[2,10]=-4
 z=np.zeros(50);z[6]=10;z[7]=10;z[8]=-10;z[9]=3;return r,np.ones(3),z

def test_W_48_triples_manual_and_zero():
 z=np.linspace(-2,3,50)[None,:];manual=[np.median(abs(z[0,i:i+3]))**2 for i in range(48)];expected=np.pi/(6-4*np.sqrt(3)+np.pi)*sum(manual)/48
 np.testing.assert_allclose(a.variance50(z),[expected],rtol=1e-12,atol=1e-14);np.testing.assert_array_equal(a.variance50(np.zeros((1,50))),0.)

def test_exact_threshold_and_sign_categories():
 z=np.array([3.,-3.,3.001,-3.001,0.]);np.testing.assert_array_equal(a.category(z,1,471),[0,0,1,0,0]);np.testing.assert_array_equal(a.category(z,1,472),[0,0,0,1,0]);np.testing.assert_array_equal(a.category(z,1,473),[1,1,0,0,1])
 r,L,z=sample();r[2,10]=1.;assert a.moments(r,L,z,1,473)[2,1:].sum()==0

def test_stock_signs_shared_overlap_barzero_and_shift():
 r,L,z=sample();up=a.moments(r,L,z,1,471);np.testing.assert_array_equal(up[:,1:],[[30,0,15],[0,15,15],[0,0,0]])
 np.testing.assert_array_equal(a.moments(r,L,z,1,472)[:,1:],[[0,0,0],[0,15,0],[0,0,0]])
 np.testing.assert_array_equal(a.moments(r,L,z,1,473)[:,1:],[[0,0,0],[0,0,0],[15,0,0]])
 altered=r.copy();altered[:,0]=100;np.testing.assert_array_equal(a.moments(altered,L,z,1,471)[:,1:],up[:,1:]);assert (a.moments(altered,L,z,1,471)[:,0]>up[:,0]).any()
 shifted=np.roll(z,1);assert not np.array_equal(a.moments(r,L,shifted,1,471)[:,1:],up[:,1:])
 order=[2,0,1];np.testing.assert_array_equal(a.moments(r[order],L[order],z,1,471),up[order])

def synthetic(days=70):
 rng=np.random.default_rng(42);dates=pd.date_range('2000-01-01',periods=days);tickers=[f'A{i}' for i in range(13)];rows=[]
 for date in dates:
  for ticker in tickers:
   for stamp,value in zip(pd.date_range(date+pd.Timedelta(hours=10),periods=51,freq='10min'),rng.normal(0,.01,51)):rows.append((ticker,stamp,value))
 stocks=pd.DataFrame(rows,columns=['ticker','timestamp','r']);rvi=pd.DataFrame(np.exp(rng.normal(0,.02,(days,51))),index=dates,columns=a.inventory.GRID);return stocks,rvi,tickers

def test_complete13_and_positive_V_and_W_calendar():
 stocks,rvi,tickers=synthetic(1)
 for n in a.RULES:
  assert len(a.daily(stocks,rvi,n,tickers))==13
  assert a.daily(stocks.loc[stocks.ticker.ne('A0')],rvi,n,tickers).empty
  flat=stocks.copy();flat.loc[flat.ticker.eq('A0'),'r']=0;assert a.daily(flat,rvi,n,tickers).empty
  assert a.daily(stocks,rvi*0+1,n,tickers).empty
  assert a.daily(stocks.iloc[1:],rvi,n,tickers).empty
  shifted=rvi.copy();shifted.index+=pd.Timedelta(days=1);assert a.daily(stocks,shifted,n,tickers).empty


def test_disjoint_h_and63_means_without_p_weighting():
 long=np.tile([10.,1.,2.,3.],(63,1));short=np.array([[999.,3.,4.,5.],[999.,5.,6.,7.]])
 np.testing.assert_allclose(a.contrast(short,long),(np.array([4.,5.,6.])-np.array([1.,2.,3.]))/(np.array([4.,5.,6.])+np.array([1.,2.,3.])+10),rtol=1e-12,atol=1e-14)
 np.testing.assert_array_equal(a.contrast(np.zeros((1,4)),np.zeros((63,4))),0.)


def test_strict_query_cold_source_date_and_stale_gap():
 days=pd.date_range('2000-01-01',periods=70);data=pd.DataFrame({'ticker':'A','date':days,'Cday':1.,'E1':np.arange(70.),'E2':2*np.arange(70.),'E3':3*np.arange(70.)});q=pd.DataFrame({'ticker':['A']*4,'date':[days[63],days[64],days[-1]+pd.Timedelta(days=7),days[-1]+pd.Timedelta(days=8)]})
 x,d=a.query_features(q,data,1);np.testing.assert_array_equal(x[0],0.);assert np.isnat(d[0]);assert d[1]==days[63].to_datetime64();np.testing.assert_allclose(x[1],a.contrast(data[['Cday','E1','E2','E3']].iloc[63:64].to_numpy(),data[['Cday','E1','E2','E3']].iloc[:63].to_numpy()),rtol=1e-12,atol=1e-14);assert np.any(x[2]!=0);np.testing.assert_array_equal(x[3],0.);assert d[3]==d[2]


def test_raw_future_mutation_fixed_query_and_history_deletion():
 stocks,rvi,tickers=synthetic();cut=rvi.index[68];q=pd.DataFrame({'ticker':['A0'],'date':[cut]});ss=stocks.copy();ss.loc[ss.timestamp.dt.normalize()>=cut,'r']*=100;rr=rvi.copy();rr.loc[rr.index>=cut]*=100
 for n in a.RULES:
  data=a.daily(stocks,rvi,n,tickers);changed=a.daily(ss,rr,n,tickers);x,d=a.query_features(q,data,5)
  for p in (changed,data.loc[data.date<cut]):
   y,e=a.query_features(q,p,5);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)


def test_outer_regression_matured_tp_strictly_less_than_query():
 p=pd.DataFrame({'ticker':['A']*8,'date':pd.date_range('2000-01-01',periods=8),'tp':pd.date_range('2000-01-02',periods=8),'rv':np.linspace(.5,2.,8),'F':np.ones(8)});X=np.random.default_rng(2).normal(size=(8,3));mut=p.copy();cut=pd.Timestamp('2000-01-05');mut.loc[mut.tp>=cut,'rv']=1e10;mask=p.date<=cut
 for k in (5,22,63):
  for x,y in zip(a.source.slopes.regression(p,X,k),a.source.slopes.regression(mut,X,k)):np.testing.assert_array_equal(x[mask],y[mask])

def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Wait for individual REZ'):a.forecasts('full',1,471)
