"""Synthetic P000 only; no real-source runner is executed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent))
import profile_core as c
import profile_run as r
import numpy as np
import pandas as pd
import pytest
from fractions import Fraction

def rv_fixture(n=150,start='2014-06-01',tickers=c.TICKERS):
 return pd.DataFrame([dict(ticker=t,date=d,rv=float(np.exp(.1*j+.001*i)),jump=0.,rsv_neg=float(np.exp(.1*j+.001*i))/2) for i,d in enumerate(pd.date_range(start,periods=n)) for j,t in enumerate(tickers)])
def spec(kind,primitive='rv',n=22,field='x',support='RV'):return dict(statistic=kind,primitive=primitive,min_n=n,field=field,unit='unit',support=support)
def bars_fixture(n=51,day='2014-06-01'):
 ts=pd.date_range(day+' 10:00',periods=n,freq='10min');return pd.DataFrame(dict(timestamp=ts,open=1.,close=np.exp(.01),high=2.,low=.5,volume=1.))
def empty_bars():return c.bar_values(bars_fixture(0),'AFLT')

def test_original_axis_zero_and_missing_do_not_shift_horizon():
 p=rv_fixture(4,tickers=['AFLT']);p.date=pd.to_datetime(['2014-06-06','2014-06-07','2014-06-10','2014-06-20']);p.rv=[1.,0.,4.,8.];p.rsv_neg=p.rv/2
 q=c.rv_values(p,'2014-01-01','2015-12-31');assert len(q)==4 and q.rv.iloc[1]==0 and pd.isna(q.logrv.iloc[1]);assert pd.isna(q.lag1_x.iloc[2])
 out=c.task_support(p,'A','2014-01-01','2015-12-31');row=next(z for z in out if z['ticker']=='AFLT' and z['h']==1);assert row['n_origins_with_target']==3 and row['n_target_zero']==1 and row['n_target_positive']==2

def test_block_pair_ends_stay_inside_and_jump_zero_denominator():
 p=rv_fixture(4,start='2015-12-30',tickers=['AFLT']);p.rv=[1.,2.,0.,3.];p.rsv_neg=p.rv/2;q=c.rv_values(p,'2016-01-01','2016-12-31');assert len(q)==2 and pd.isna(q.lag1_x.iloc[0]);assert pd.isna(q.jump_half.iloc[0]);assert q.jump_positive.iloc[0]==0
 assert c.statistic(pd.DataFrame(dict(rv=[0.]*22)),spec('median'))[0]==0
 bad=p.copy();bad.loc[0,'jump']=2.
 with pytest.raises(AssertionError):c.rv_values(bad,'2014-01-01','2018-12-31')

def test_ols_acf_and_half_life_with_exact_identification():
 x=np.linspace(-3,3,200);f=pd.DataFrame(dict(lag1_x=x,lag1_y=.4+.75*x))
 np.testing.assert_allclose(c.statistic(f,spec('slope','lag1',126))[0],.75,rtol=0,atol=1e-15);np.testing.assert_allclose(c.statistic(f,spec('intercept','lag1',126))[0],.4,rtol=0,atol=1e-15);np.testing.assert_allclose(c.statistic(f,spec('half_life','lag1',126))[0],np.log(.5)/np.log(.75),rtol=0,atol=1e-14)
 for phi,reason in [(0.,'oscillatory'),(-.1,'oscillatory'),(1.1,'nondecaying')]:
  f.lag1_y=phi*x;value,n,status=c.statistic(f,spec('half_life','lag1',126));assert pd.isna(value) and n==200 and status==reason
 f.lag1_x=np.pi;assert c.statistic(f,spec('slope','lag1',126))[2]=='zero_variance'

def test_median_of_other16_log_values_and_complete_dates():
 p=rv_fixture(2);q=c.market_values(p,'2014-01-01','2015-12-31');own=q.loc[q.ticker.eq('AFLT')].market_x.to_numpy();changed=p.copy();changed.loc[changed.ticker.eq('AFLT'),'rv']*=1e6
 np.testing.assert_array_equal(own,c.market_values(changed,'2014-01-01','2015-12-31').loc[lambda x:x.ticker.eq('AFLT'),'market_x'])
 np.testing.assert_allclose(own[0],np.median(np.arange(1,17)*.1),rtol=0,atol=1e-15)
 p.loc[p.ticker.eq('AFLT')&p.date.eq(p.date.max()),'rv']=0;assert c.market_values(p,'2014-01-01','2015-12-31').date.nunique()==1

def test_scalar_quantiles_mad_and_min_history():
 f=pd.DataFrame(dict(logrv=np.arange(22.),rv=np.arange(22.)));assert c.statistic(f,spec('iqr','logrv'))[0]==10.5;assert c.statistic(f,spec('mad','logrv'))[0]==5.5
 assert c.statistic(f.iloc[:21],spec('mean'))[2]=='min_history'

def test_bar_windows_eligibility_zero_sums_and_nominal_scale():
 p=bars_fixture();q=c.bar_values(p,'AFLT').iloc[0];assert q.open6==q.close6==q.valid24==1;np.testing.assert_allclose(q.turnover_hhi,1/51,rtol=0,atol=1e-15);np.testing.assert_allclose(q.open_turnover_share,6/51,rtol=0,atol=1e-15)
 scaled=p.copy();scaled[['open','high','low','close']]*=7;scaled.volume*=100;other=c.bar_values(scaled,'AFLT').iloc[0]
 for name in ('turnover_hhi','open_turnover_share','close_turnover_share','open_energy_share','close_energy_share'):np.testing.assert_allclose(q[name],other[name],rtol=0,atol=1e-14)
 p=bars_fixture(23);z=c.bar_values(p,'AFLT').iloc[0];assert not z.valid24 and pd.isna(z.window_body)
 p=bars_fixture(24);p[['open','close']]=1.;p.volume=0.;z=c.bar_values(p,'AFLT').iloc[0];assert z.window_negative==0 and pd.isna(z.turnover_hhi) and pd.isna(z.open_energy_share)


def test_missing_window_is_not_last_six_or_zero():
 p=bars_fixture().drop(index=0);q=c.bar_values(p,'AFLT').iloc[0];assert q.valid24 and q.close6 and not q.open6 and pd.isna(q.open_turnover_share)
 p=bars_fixture(24);q=c.bar_values(p,'AFLT').iloc[0];assert not q.close6 and pd.isna(q.close_energy_share)
 bad=bars_fixture();bad.loc[0,'low']=3.
 with pytest.raises(AssertionError):c.bar_values(bad,'AFLT')

def test_near_zero_body_uses_exact_binary_price_product():
 assert c.stable_body([1.,2.],[2.,1.])==0
 p=1.1;q=1/p
 for v in (q,np.nextafter(q,0.),np.nextafter(q,np.inf)):
  exact=Fraction.from_float(p)*Fraction.from_float(float(v));value=c.stable_body([1.,1.],[p,v]);assert np.sign(value)==(int(exact>1)-int(exact<1))


def test_bootstrap_index_contract_and_empty_rng_no_consume():
 g=np.random.Generator(np.random.PCG64(600000));state=str(g.bit_generator.state);assert c.block_indices(21,g).shape==(0,21) and str(g.bit_generator.state)==state
 ix=c.block_indices(23,g);assert ix.shape==(499,23) and (ix>=0).all() and (ix<23).all();assert (np.diff(ix[:,:22],axis=1)==1).all();np.testing.assert_array_equal(c.block_indices(22,g),np.tile(np.arange(22),(499,1)))


def test_bootstrap_keeps_original_pairs_and_ci_rules():
 f=pd.DataFrame(dict(lag1_x=np.arange(126.),lag1_y=.4+.75*np.arange(126.)));indices=np.tile(np.r_[np.arange(63,126),np.arange(63)],(499,1));q=c.summarize(f,[spec('slope','lag1',126)],indices,'A','AFLT','RV')[0];np.testing.assert_allclose([q['estimate'],q['ci_low'],q['ci_high']],[.75]*3,rtol=0,atol=1e-15);assert q['bootstrap_defined']==499
 q=c.summarize(f,[spec('slope','lag1',126)],indices[:249],'A','AFLT','RV')[0];assert pd.isna(q['ci_low']) and q['ci_reason']=='insufficient_bootstrap'
 f.lag1_x=1.;q=c.summarize(f,[spec('slope','lag1',126)],indices,'A','AFLT','RV')[0];assert pd.isna(q['estimate']) and q['reason']=='zero_variance' and q['ci_reason']=='point_undefined'


def test_task_support_all4x51_and_both_end_cutoff():
 p=rv_fixture(25)
 rows=[z for block,start,end in c.BLOCKS for z in c.task_support(p,block,start,end)];assert len(rows)==204;assert len({(z['block'],z['ticker'],z['h']) for z in rows})==204
 assert next(z for z in rows if z['block']=='A' and z['ticker']=='AFLT' and z['h']==22)['n_mature']==3
 assert next(z for z in rows if z['block']=='B' and z['ticker']=='AFLT' and z['h']==1)['n_mature']==0


def test_source_normalization_sha_and_exact_prefix():
 p=rv_fixture(3);a=r.normalize_rv(p);b=r.normalize_rv(p.sample(frac=1,random_state=1));assert r.sha(a)==r.sha(b);b.loc[0,'rv']=2;assert r.sha(a)!=r.sha(b)
 p=r.normalize_bars(bars_fixture(),'AFLT');assert list(p.columns)==r.BARCOLS and p.timestamp.dtype==np.dtype('datetime64[ns]')


def test_entire_pipeline_future_mutation_and_physical_truncation():
 early=rv_fixture(25);future=rv_fixture(25,start='2016-03-01');p=pd.concat([early,future],ignore_index=True);specs=pd.read_csv(Path(__file__).parent/'FIELD_SPEC.csv').to_dict('records')
 # Exercise every field without a costly full499 resampling of synthetic tiny data.
 original=c.block_indices
 c.block_indices=lambda n,rng:original(n,rng,B=3)
 try:
  a=r.execute(p,empty_bars(),specs);changed=p.copy();mask=changed.date.ge('2016-01-01');changed.loc[mask,['rv','rsv_neg']]*=100000
  b=r.execute(changed,empty_bars(),specs);cut=r.execute(early,empty_bars(),specs)
 finally:c.block_indices=original
 for name in ('PROFILE','TASK_SUPPORT','COVERAGE','VALUES_RV','MARKET_VALUES','UNAVAILABLE'):
  x=a[name].loc[a[name].block.eq('A')].reset_index(drop=True);pd.testing.assert_frame_equal(x,b[name].loc[b[name].block.eq('A')].reset_index(drop=True),check_exact=True);pd.testing.assert_frame_equal(x,cut[name].loc[cut[name].block.eq('A')].reset_index(drop=True),check_exact=True)
 assert len(a['PROFILE'])==4*17*26
