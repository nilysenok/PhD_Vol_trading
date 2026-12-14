"""Independent wick geometry, saturation and complete-day chronology tests."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit495',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi495_497.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def random_prices(days=2):
 rng=np.random.default_rng(42);O=np.exp(rng.normal(0,.01,(days,51)));C=O*np.exp(rng.normal(0,.01,(days,51)));H=np.maximum(O,C)*np.exp(rng.uniform(0,.02,(days,51)));L=np.minimum(O,C)*np.exp(-rng.uniform(0,.02,(days,51)));return O,H,L,C

def frame(prices):
 O,H,L,C=prices;rows=[]
 for i in range(len(O)):
  for j,d in enumerate(pd.date_range(pd.Timestamp('2000-01-01')+pd.Timedelta(days=i,hours=10),periods=51,freq='10min')):rows.append(('A',d,O[i,j],H[i,j],L[i,j],C[i,j]))
 return pd.DataFrame(rows,columns=['ticker','timestamp','open','high','low','close'])

def test_hand_constant_wicks_and_flat_candle():
 u=.1;d=.2;O=C=np.ones((1,51));H=np.full((1,51),np.exp(u));L=np.full((1,51),np.exp(-d));den=(u+d)**2
 np.testing.assert_allclose(a.channels_day(O,H,L,C,495),[[u*u/den,d*d/den,2*u*d/den]],rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.channels_day(O,H,L,C,496),np.array([[u*u/den,d*d/den,2*u*d/den]])*50/51,rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.channels_day(O,H,L,C,497),[[0,0,(u*u+d*d)/den*50/51]],rtol=1e-12,atol=1e-14)
 for n in a.RULES:np.testing.assert_array_equal(a.channels_day(O,O,O,O,n),0.)


def test_manual_pairs_and_saturation_of_future_confirmation():
 O=np.ones((1,51));C=np.full((1,51),np.exp(.5));C[0,0]=1;H=C.copy();L=C.copy();H[0,0]=np.exp(.1);L[0,0]=np.exp(-.2);O[:]=C
 np.testing.assert_allclose(a.channels_day(O,H,L,C,497),[[.01/.09,0,.04/.09]],rtol=1e-12,atol=1e-14)
 C[0,1:]=np.exp(-.7);O[:]=C;H[0,1:]=C[0,1:];L[0,1:]=C[0,1:]
 np.testing.assert_allclose(a.channels_day(O,H,L,C,497),[[0,.04/.09,.01/.09]],rtol=1e-12,atol=1e-14)


def test_reciprocal_price_mirror_and_unit_invariance():
 O,H,L,C=random_prices()
 for n in a.RULES:
  actual=a.channels_day(O,H,L,C,n);mirror=a.channels_day(1/O,1/L,1/H,1/C,n);np.testing.assert_allclose(mirror,actual[:,[1,0,2]],rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(a.channels_day(O*1024,H*1024,L*1024,C*1024,n),actual,rtol=1e-12,atol=1e-14)


def test_day_edges_never_form_pairs_and_single_paper_accepted():
 O=H=L=C=None
 O=np.ones((2,51));C=O.copy();H=O.copy();L=O.copy();H[0,-1]=np.exp(.1);L[0,-1]=np.exp(-.2);H[1,0]=np.exp(.3);L[1,0]=np.exp(-.4)
 p=frame((O,H,L,C))
 for n in (496,497):np.testing.assert_array_equal(a.daily(p,n)[['x1','x2','x3']].iloc[0],0.)
 assert len(a.daily(p,495))==2
 incomplete=p.drop(index=0);assert len(a.daily(incomplete,495))==1 and a.daily(incomplete,495).date.iloc[0]==pd.Timestamp('2000-01-02')


def test_OHLC_and_grid_guards():
 p=frame(random_prices(1)).drop(columns='ticker');assert len(a.prepare(p,'A'))==51
 for bad in (pd.concat([p,p.iloc[:1]]),p.assign(high=0.),p.assign(low=p.close*2)):
  with pytest.raises(AssertionError):a.prepare(bad,'A')
 off=p.copy();off.loc[0,'timestamp']+=pd.Timedelta(seconds=1)
 with pytest.raises(AssertionError):a.prepare(off,'A')


def test_previous63_median_then_h_mean_and_strict_staleness():
 dates=pd.date_range('2000-01-01',periods=70);data=pd.DataFrame({'ticker':'A','date':dates,'x1':np.arange(70.),'x2':np.arange(70.)*2,'x3':np.arange(70.)*3});centered=a.previous.centered(data);assert centered.date.iloc[0]==dates[63]
 np.testing.assert_array_equal(centered[['x1','x2','x3']].iloc[0],[32.,64.,96.]);q=pd.DataFrame({'ticker':['A']*4,'date':[dates[64],dates[65],dates[-1]+pd.Timedelta(days=7),dates[-1]+pd.Timedelta(days=8)]});x,d=a.source.old.features(q,centered,2)
 np.testing.assert_array_equal(x[0],0.);np.testing.assert_array_equal(x[1],[32,64,96]);assert d[0]==dates[63].to_datetime64();assert np.any(x[2]!=0);np.testing.assert_array_equal(x[-1],0.)


def test_raw_future_inputs_do_not_change_fixed_query():
 p=frame(random_prices(75));cut=pd.Timestamp('2000-03-11');q=pd.DataFrame({'ticker':['A'],'date':[cut]});changed=p.copy();changed.loc[changed.timestamp.dt.normalize()>=cut,'high']*=2;changed.loc[changed.timestamp.dt.normalize()>=cut,'low']/=2
 for n in a.RULES:
  before=a.previous.centered(a.daily(p,n));after=a.previous.centered(a.daily(changed,n));assert not np.allclose(before.loc[before.date>=cut,['x1','x2','x3']],after.loc[after.date>=cut,['x1','x2','x3']]);x,d=a.source.old.features(q,before,5);y,e=a.source.old.features(q,after,5);np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(d,e)


def test_outer_regression_matured_tp_strictly_less_than_query():
 p=pd.DataFrame({'ticker':['A']*8,'date':pd.date_range('2000-01-01',periods=8),'tp':pd.date_range('2000-01-02',periods=8),'rv':np.linspace(.5,2.,8),'F':np.ones(8)});X=np.random.default_rng(2).normal(size=(8,3));mut=p.copy();cut=pd.Timestamp('2000-01-05');mut.loc[mut.tp>=cut,'rv']=1e10;mask=p.date<=cut
 for k in (5,22,63):
  for x,y in zip(a.source.slopes.regression(p,X,k),a.source.slopes.regression(mut,X,k)):np.testing.assert_array_equal(x[mask],y[mask])


def test_gate():
 assert not a.APPROVED
 with pytest.raises(AssertionError,match='Wait for individual REZ'):a.forecasts('full',1,495)
