from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked423',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi423_425.py');a=importlib.util.module_from_spec(s);s.loader.exec_module(a)
U=[f'T{i:02}' for i in range(17)]

def test_directed_orientation_and_constants():
 rng=np.random.default_rng(42);e=rng.normal(size=(252,17));e[1:,0]=e[:-1,1];e[:,5]=.1
 W=a.directed(e,1);np.testing.assert_allclose(W[0,1],1.,rtol=1e-12,atol=1e-14);assert abs(W[1,0])<.3
 np.testing.assert_array_equal(W[5],0.);np.testing.assert_array_equal(W[:,5],0.);np.testing.assert_array_equal(np.diag(W),0.)
 for i,j in [(0,1),(3,7),(9,14)]:np.testing.assert_allclose(W[i,j],np.corrcoef(e[1:,i],e[:-1,j])[0,1],rtol=1e-12,atol=1e-14)
 np.testing.assert_array_equal(a.weight_control(W,424,U),W.T)

def test_permutation_no_fixed_neighbor_and_row_weights():
 W=np.arange(17*17.).reshape(17,17)-144.;np.fill_diagonal(W,0.)
 q=a.weight_control(W,425,U);np.testing.assert_array_equal(np.diag(q),0.)
 for i in range(17):
  others=[j for j in range(17) if j!=i]
  np.testing.assert_array_equal(np.sort(W[i,others]),np.sort(q[i,others]))
  for pos,j in enumerate(others):assert q[i,others[(pos+8)%16]]==W[i,j] and others[(pos+8)%16]!=j


def test_own_only_signs_and_normalization_threshold():
 e=np.arange(17.)-8.;W=np.zeros((17,17));W[0,1]=2.;W[0,2]=-3.;W[1,3]=1e-12;W[2,4]=2e-12
 q=a.neighbors(W,e);np.testing.assert_array_equal(q[0],[e[1],e[2],e[0]]);assert q[1,0]==0. and q[2,0]==e[4]
 own=a.neighbors(a.weight_control(W,423,U),e);np.testing.assert_array_equal(own[:,:2],0.);np.testing.assert_array_equal(own[:,2],e)


def test_same_dates_full252_history_and_own_channel():
 rng=np.random.default_rng(44);e=pd.DataFrame(rng.normal(size=(255,17)),index=pd.date_range('2014-01-01',periods=255),columns=U)
 for n in (423,424,425):
  q=a.daily(e,5,n,U);assert len(q)==3*17 and q.date.min()==e.index[252]
  for date,g in q.groupby('date'):np.testing.assert_array_equal(g.set_index('ticker').loc[U,'x3'],e.loc[date])
 #With fewer than252 previous complete vectors, nobody has a signal.
 assert a.daily(e.iloc[:252],5,425,U).empty


def test_future_and_strict_query_source():
 rng=np.random.default_rng(45);e=pd.DataFrame(rng.normal(size=(258,17)),index=pd.date_range('2014-01-01',periods=258),columns=U);cut=e.index[255];other=e.copy();other.loc[other.index>=cut]=1e10
 query=pd.DataFrame(dict(ticker=['T00'],date=[cut]))
 for n in (423,424,425):
  x,d=a.old.features(query,a.daily(e,5,n,U),1);y,f=a.old.features(query,a.daily(other,5,n,U),1);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,f);assert d[0]<np.datetime64(cut)


def test_slopes_strict_maturity():
 p=pd.DataFrame(dict(ticker=['A']*8,date=pd.date_range('2000-01-01',periods=8),tp=pd.date_range('2000-01-02',periods=8),rv=np.linspace(.5,2.,8),F=np.ones(8)));X=np.column_stack([np.linspace(.1,.8,8),np.linspace(-.2,.3,8),np.ones(8)*.1]);other=p.copy();cut=pd.Timestamp('2000-01-05');other.loc[other.tp.ge(cut),'rv']=1e10
 for k in (5,22,63):
  for x,y in zip(a.slopes.regression(p,X,k),a.slopes.regression(other,X,k)):np.testing.assert_array_equal(x[p.date.le(cut)],y[p.date.le(cut)])


def test_rv_complete_calendar_exclusion_and_strict22_median():
 days=pd.date_range('2015-01-01',periods=60);raw=pd.DataFrame([dict(date=d,ticker=t,rv=float(j+1)*(i+1)) for j,d in enumerate(days) for i,t in enumerate(U)])
 raw=raw.loc[~(raw.date.eq(days[10])&raw.ticker.eq(U[0]))]
 table,y,e=a.normalized(raw,U);assert days[10] not in table.index and pd.Timestamp('2015-01-20') not in table.index
 assert y.index[0]==table.index[22]
 np.testing.assert_array_equal(y.iloc[0],np.log(table.iloc[22]/table.iloc[:22].median()))
 np.testing.assert_array_equal(e.iloc[0],y.iloc[0]-np.median(y.iloc[0]))
