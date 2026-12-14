"""Independent archive-step centering, delayed pairs and strict query tests."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit456',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi456_458.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def state(size=300):
 rng=np.random.default_rng(42);p=pd.DataFrame(rng.normal(size=(size,4)),columns=['a1','a2','a3','g']);p['ticker']='A';p['date']=pd.date_range('2000-01-01',periods=size,freq='2D');return p

def test_previous63_centering_constant_background_and_current_excluded():
 p=pd.DataFrame(np.tile([1.,2.,3.,4.],(70,1)),columns=['v1','v2','v3','logrisk']);z=a.centered(p);assert z.index[0]==63 and len(z)==7;np.testing.assert_array_equal(z,0.)
 p.loc[63]=[11.,12.,13.,14.];z=a.centered(p);np.testing.assert_array_equal(z.loc[63],10.)
 expected=(p.loc[64]-p.loc[1:63].mean()).to_numpy();np.testing.assert_allclose(z.loc[64],expected,rtol=1e-12,atol=1e-14)

def test_projection_log_energy_cap_and_zero_market_or_stock():
 rng=np.random.default_rng(2);H=rng.normal(size=(63,9));d=rng.normal(size=9);v,g=a.observed(H,d)
 A=H[:,7];b=sum(A*H[:,8])/sum(A*A);Y=H[:,8]-b*A;yd=d[8]-b*d[7]
 np.testing.assert_allclose(g,np.log1p(min(9.,yd*yd/np.mean(Y*Y))),rtol=1e-12,atol=1e-14)
 d[8]=1e9;np.testing.assert_allclose(a.observed(H,d)[1],np.log(10),rtol=1e-12,atol=1e-14)
 z=H.copy();z[:,7]=0;assert a.observed(z,d)[1]==0
 z=H.copy();z[:,8]=0;assert a.observed(z,d)[1]==0
 # A zero sector eliminates v but must not erase a valid stock-energy logarithm.
 z=H.copy();z[:,0]=z[:,7];v,g=a.observed(z,d);np.testing.assert_array_equal(v,0.);assert g>0

def test_two_exact63_warmups_and_common_calendar():
 rng=np.random.default_rng(3);dates=pd.date_range('2000-01-01',periods=129);indices=pd.DataFrame(rng.normal(size=(129,8)),index=dates,columns=a.previous.sector.NAMES);stocks=pd.DataFrame({'ticker':'A','date':dates,'Y':rng.normal(size=129)})
 z=a.daily(stocks,indices);assert len(z)==3 and z.date.iloc[0]==dates[126]
 short=a.daily(stocks,indices.drop(dates[2]));assert short.date.iloc[0]==dates[127] and len(short)==2
 assert a.daily(stocks.iloc[:126],indices).empty

def test_exact252_pairs_lag_h_plus_one_and_first_common_index():
 p=state();A=p[['a1','a2','a3']].to_numpy();G=p.g.to_numpy()
 for h in (1,5,22):
  first=252+h
  for n in a.RULES:
   assert a.propagation(p.iloc[:first],h,n).empty
   got=a.propagation(p,h,n);assert got.date.iloc[0]==p.date.iloc[first]
   if n==456:want=np.mean(A[first-h+1:first+1],axis=0)
   else:
    want=[]
    for j in range(3):
     u=[A[s-h-1,j] for s in range(first-251,first+1)];q=[A[s,j] if n==457 else G[s] for s in range(first-251,first+1)]
     want.append(sum(x*y for x,y in zip(u,q))/(1+sum(x*x for x in u))*A[first,j])
   np.testing.assert_allclose(got[['x1','x2','x3']].iloc[0],want,rtol=1e-12,atol=1e-14)

def test_no_average_of_predicted_states_and_different_g_channel():
 p=state();h=22
 for n in (457,458):
  result=a.propagation(p,h,n);q=pd.DataFrame({'ticker':['A'],'date':[result.date.iloc[0]+pd.Timedelta(days=1)]});x,d=a.source.old.features(q,result,1)
  np.testing.assert_allclose(x[0],result[['x1','x2','x3']].iloc[0],rtol=1e-12,atol=1e-14);assert np.any(x!=0)
 assert not np.allclose(a.propagation(p,h,457)[['x1','x2','x3']],a.propagation(p,h,458)[['x1','x2','x3']])

def test_neutral_records_keep_source_strict_date_and_seven_day_gap():
 p=state();p[['a1','a2','a3','g']]=0
 for n in a.RULES:
  z=a.propagation(p,5,n);assert len(z)>0;np.testing.assert_array_equal(z[['x1','x2','x3']],0.)
 hist=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2000-01-01']),'x1':[1.],'x2':[2.],'x3':[3.]});q=pd.DataFrame({'ticker':['A']*4,'date':pd.to_datetime(['2000-01-01','2000-01-02','2000-01-08','2000-01-09'])});x,d=a.source.old.features(q,hist,1)
 np.testing.assert_array_equal(x,[[0]*3,[1,2,3],[1,2,3],[0]*3]);assert np.isnat(d[0]) and d[3]==np.datetime64('2000-01-01')

def test_fixed_queries_future_mutation_and_deletion():
 p=state();cut=p.date.iloc[280];q=pd.DataFrame({'ticker':['A'],'date':[cut]});changed=p.copy();changed.loc[changed.date>=cut,['a1','a2','a3','g']]*=100
 for n in a.RULES:
  x,d=a.source.old.features(q,a.propagation(p,5,n),1)
  for v in (changed,p.loc[p.date<cut]):
   y,e=a.source.old.features(q,a.propagation(v,5,n),1);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)

def test_outer_regression_matured_tp_strictly_less_than_query():
 p=pd.DataFrame({'ticker':['A']*8,'date':pd.date_range('2000-01-01',periods=8),'tp':pd.date_range('2000-01-02',periods=8),'rv':np.linspace(.5,2.,8),'F':np.ones(8)});X=np.random.default_rng(2).normal(size=(8,3));mut=p.copy();cut=pd.Timestamp('2000-01-05');mut.loc[mut.tp>=cut,'rv']=1e10;mask=p.date<=cut
 for k in (5,22,63):
  for x,y in zip(a.source.slopes.regression(p,X,k),a.source.slopes.regression(mut,X,k)):np.testing.assert_array_equal(x[mask],y[mask])

def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Wait for individual REZ'):a.forecasts('full',1,456)

def test_raw_inputs_future_mutation_fixed_query_full_pipeline():
 rng=np.random.default_rng(16);dates=pd.date_range('2000-01-01',periods=410);I=pd.DataFrame(rng.normal(size=(410,8)),index=dates,columns=a.previous.sector.NAMES);S=pd.DataFrame({'ticker':'A','date':dates,'Y':rng.normal(size=410)});cut=dates[400];q=pd.DataFrame({'ticker':['A'],'date':[cut]})
 modified=I.copy();modified.loc[modified.index>=cut]*=100;ss=S.copy();ss.loc[ss.date>=cut,'Y']+=100
 one=a.daily(S,I);two=a.daily(ss,modified)
 for n in a.RULES:
  x,d=a.source.old.features(q,a.propagation(one,5,n),1);y,e=a.source.old.features(q,a.propagation(two,5,n),1);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)
