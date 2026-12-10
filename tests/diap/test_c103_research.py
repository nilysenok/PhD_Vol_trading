"""C103 synthetic checks: no real market reads."""
import importlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/diap'))
import c103_independent_models as own_models

def models():return importlib.import_module('c103_models')

def samples(n=130):
    z=np.arange(n,dtype=float);r=np.sin(z*.7);vr=np.cos(z*.3)
    return pd.DataFrame({'label_end':pd.date_range('2020-01-01',periods=n,freq='h'),
                          'r':r,'vr':vr,'y':.003+.1*r-.2*vr})

def test_ols_known_coefficients_and_own_svd():
    s=samples();hour=pd.Timestamp('2020-02-01');signal=hour+pd.Timedelta(hours=1)
    actual,j=models().fit_ols(s,hour,signal,['r','vr'])
    expected,_=own_models.fit_ols(s,hour,signal,['r','vr'])
    np.testing.assert_allclose(actual,[.003,.1,-.2],atol=1e-12)
    np.testing.assert_allclose(actual,expected,atol=1e-12)
    assert j['rank']==3 and j['n']==130

def test_ols_purges_targets_ending_at_or_after_hour_start():
    s=samples(124);hour=s.label_end.iloc[120];signal=hour+pd.Timedelta(hours=1)
    actual,j=models().fit_ols(s,hour,signal,['r','vr'])
    assert j['n']==120 and j['label_end_max']<hour
    s.loc[120:,'y']=999999
    same,_=models().fit_ols(s,hour,signal,['r','vr'])
    np.testing.assert_array_equal(actual,same)

def test_ols_no_rank_or_minimum_fallback():
    s=samples();hour=pd.Timestamp('2020-02-01');signal=hour+pd.Timedelta(hours=1)
    assert models().fit_ols(s.iloc[:119],hour,signal,['r','vr'])[0] is None
    models().fit_ols(s,hour,signal,['r','vr']) #valid previous call must not become fallback
    s['vr']=2*s.r
    assert models().fit_ols(s,hour,signal,['r','vr'])[0] is None


@pytest.mark.parametrize('bad',[np.inf,np.nan])
def test_ols_nonfinite_defined_sample_rejected(bad):
    s=samples(130);s.loc[125,'r']=bad
    hour=pd.Timestamp('2020-02-01')
    assert models().fit_ols(s,hour,hour+pd.Timedelta(hours=1),['r','vr'])[0] is None

def test_independent_per_ticker_estimates_not_pooled():
    hour=pd.Timestamp('2020-02-01')
    for ticker in range(17):
        s=samples();s.y+=ticker*.01
        coef,_=models().fit_ols(s,hour,hour+pd.Timedelta(hours=1),['r','vr'])
        assert coef[0]==pytest.approx(.003+ticker*.01)

def test_bernoulli_minimum_strict_label_end_and_laplace():
    end=pd.Timestamp('2020-01-31 12:00')
    exp=[{'label_end':end-pd.Timedelta(days=30-i),'win':i<20} for i in range(30)]
    assert models().bernoulli(exp[:29],end)[0] is None
    p,j=models().bernoulli(exp+[{'label_end':end,'win':True}],end)
    assert p==pytest.approx(21/32) and j['n']==30
    assert p==own_models.bernoulli(exp,end)[0]

def raw_bars(times,close=None,volume=None):
    n=len(times);c=np.full(n,10.) if close is None else np.asarray(close,float)
    return pd.DataFrame({'vremya':pd.to_datetime(times),'open':c.copy(),'high':c+.5,
                         'low':c-.5,'close':c,'volume':np.ones(n) if volume is None else volume})

def test_closed_hour_label_uses_exact_entry_and_delayed_timer_open():
    inputs=importlib.import_module('c103_inputs')
    times=list(pd.date_range('2020-01-02 10:00',periods=12,freq='10min'))+[pd.Timestamp('2020-01-02 12:40')]
    b=raw_bars(times);b.loc[6,'open']=11.;b.loc[12,'open']=12.
    actual=inputs.prepare(b)['hours'];expected=own_models.prepare(b)['hours']
    assert actual.label_end.iloc[0]==pd.Timestamp('2020-01-02 12:40')
    assert actual.y.iloc[0]==pytest.approx(np.log(12/11))
    np.testing.assert_allclose(actual.y,expected.y,equal_nan=True)
    missing=b.drop(6).reset_index(drop=True)
    assert pd.isna(inputs.prepare(missing)['hours'].y.iloc[0])

def test_incomplete_clock_block_cannot_compress_slots():
    inputs=importlib.import_module('c103_inputs')
    times=list(pd.date_range('2020-01-02 10:00',periods=18,freq='10min'))
    b=raw_bars(times).drop(7).reset_index(drop=True)
    h=inputs.prepare(b)['hours']
    assert list(h.start)==[pd.Timestamp('2020-01-02 10:00'),pd.Timestamp('2020-01-02 12:00')]

def test_zero_last_hour_volume_blocks_event_but_retains_training_label():
    inputs=importlib.import_module('c103_inputs')
    b=raw_bars(pd.date_range('2020-01-02 10:00',periods=13,freq='10min'))
    b.loc[5,'volume']=0
    h=inputs.prepare(b)['hours']
    assert not h.last_positive.iloc[0] and pd.notna(h.y.iloc[0])

def test_ols_defined_availability_separate_from_finite_guard():
    s=samples(132);s['features_defined']=True;s.loc[131,'features_defined']=False;s.loc[131,'r']=np.nan
    hour=pd.Timestamp('2020-02-01')
    coef,j=models().fit_ols(s,hour,hour+pd.Timedelta(hours=1),['r','vr'])
    assert coef is not None and j['n']==131
    s.loc[130,'r']=np.nan
    assert models().fit_ols(s,hour,hour+pd.Timedelta(hours=1),['r','vr'])[0] is None

def test_ols_window_uses_only_last252_defined_closed_rows():
    s=samples(300);s.loc[:47,'y']=999999
    hour=pd.Timestamp('2020-02-01')
    coef,j=models().fit_ols(s,hour,hour+pd.Timedelta(hours=1),['r','vr'])
    np.testing.assert_allclose(coef,[.003,.1,-.2],atol=1e-12)
    assert j['n']==252

def test_raw_weekend_carry_does_not_change_legacy_fills():
    inputs=importlib.import_module('c103_inputs')
    standard=raw_bars(['2020-01-03 17:00','2020-01-03 18:00','2020-01-06 10:00'])
    raw=raw_bars(['2020-01-03 06:00','2020-01-03 17:00','2020-01-03 18:00','2020-01-04 10:00','2020-01-06 10:00','2020-01-06 19:00'])
    np.testing.assert_array_equal(inputs.carry_legacy(standard,np.array([0.,1.,0.]),raw),[0,0,1,1,0,0])
    with pytest.raises(ValueError):inputs.carry_legacy(standard,np.array([0.,1.,0.]),raw.drop(2))

def known_context(name):
    inputs=importlib.import_module('c103_inputs')
    b=raw_bars(pd.date_range('2020-01-02 10:00',periods=18,freq='10min'),volume=np.full(18,10.))
    b['open']=11.;b['close']=11.;b['high']=12.;b['low']=10.
    if name=='S5-1':b.loc[5,'close']=9.8;b.loc[6,'close']=10.2
    elif name=='S5-3':
        b.loc[0,'open']=11.;b.loc[2,'close']=10.4;b.loc[3,'open']=10.4;b.loc[5,'close']=10.2;b.loc[6,'close']=10.3
    elif name=='S6-2':
        b.loc[:2,['high','low','close']]=9.
        b.loc[3:5,['high','low','close']]=8.
        b.loc[6,['high','low','close','volume']]=[10.,10.,10.,100.]
    ctx=inputs.prepare(b);day=b.vremya.iloc[0].normalize()
    for key,value in dict(P=12.,S1=10.,S2=8.,atr20=2.,vol20=100.,close=12.,opening=9.,previous_close=12.).items():
        ctx['days'].loc[day,key]=value
    return b,ctx


@pytest.mark.parametrize('name',['S5-1','S5-3','S6-2'])
def test_three_known_price_events_match_independent(name):
    import c103_independent as own
    ev=importlib.import_module('c103_events');b,ctx=known_context(name)
    a=ev.generate(b,name,context=ctx)['events'];o=own.generate(b,name,context=ctx)['events']
    assert list(a.signal_bar)==list(o.signal_bar)==[6]
    for key in ['target','lower','eligible','cap']:np.testing.assert_array_equal(a[key],o[key])

def test_round_return_sixth_existing_bar_allowed_seventh_rejected():
    ev=importlib.import_module('c103_events');b,ctx=known_context('S5-1')
    b.loc[:,'close']=9.8;b.loc[0,'close']=11.;b.loc[7,'close']=10.2
    ctx['bars']=importlib.import_module('c103_inputs').normalize(b)
    assert list(ev.generate(b,'S5-1',context=ctx)['events'].signal_bar)==[7]
    b.loc[7,'close']=9.8;b.loc[8,'close']=10.2;ctx['bars']=importlib.import_module('c103_inputs').normalize(b)
    assert ev.generate(b,'S5-1',context=ctx)['events'].empty

def test_impact_recovery_above_target_is_still_eligible():
    ev=importlib.import_module('c103_events');b,ctx=known_context('S5-3')
    b.loc[6,'close']=13.;ctx['bars']=importlib.import_module('c103_inputs').normalize(b)
    row=ev.generate(b,'S5-3',context=ctx)['events'].iloc[0]
    assert row.eligible and row.signal_bar==6

def test_impact_cancel_precedes_rise_after_zero_volume_bar():
    ev=importlib.import_module('c103_events');b,ctx=known_context('S5-3')
    b.loc[6,['close','volume']]=[7.5,0.];b.loc[7,'close']=7.8
    ctx['bars']=importlib.import_module('c103_inputs').normalize(b)
    assert ev.generate(b,'S5-3',context=ctx)['events'].empty

def test_missing_halfhour_breaks_impulse_pair():
    ev=importlib.import_module('c103_events');b,ctx=known_context('S5-3')
    b.loc[6,'open']=10.4;b.loc[8,'close']=10.2;b.loc[9,'close']=10.3
    b=b.drop(4).reset_index(drop=True);ctx['bars']=importlib.import_module('c103_inputs').normalize(b)
    assert ev.generate(b,'S5-3',context=ctx)['events'].empty

def test_impact_no_second_arm_after_timeout():
    ev=importlib.import_module('c103_events');b,ctx=known_context('S5-3')
    b.loc[6:8,'close']=[10.15,10.1,10.05]
    b.loc[6,'open']=10.3;b.loc[9,'open']=10.05;b.loc[11,'close']=10.01;b.loc[12,'close']=10.1
    ctx['bars']=importlib.import_module('c103_inputs').normalize(b)
    assert ev.generate(b,'S5-3',context=ctx)['events'].empty

def test_entry_gap_not_filtered_and_only_close_barrier_executes_next_open():
    import c103_independent as own
    ev=importlib.import_module('c103_events');exe=importlib.import_module('c103_execution')
    b,ctx=known_context('S5-1');events=ev.generate(b,'S5-1',context=ctx)
    b.loc[7,['open','high','low','close']]=[14.,15.,8.,11.]
    b.loc[8,'close']=12.
    a=exe.simulate(b,events)['position'];expected=own.execute(b,events['events'])
    np.testing.assert_array_equal(a,expected)
    assert a[7]==1 and a[8]==1 and a[9]==0

def test_pending_entry_at_1800_is_cancelled_without_turnover():
    ev=importlib.import_module('c103_events');exe=importlib.import_module('c103_execution')
    b=raw_bars(['2020-01-02 17:50','2020-01-02 18:00'])
    normalized=importlib.import_module('c103_inputs').normalize(b)
    item=ev.event(0,normalized,b.vremya.iloc[0].normalize(),12.,8.)
    r=exe.simulate(b,pd.DataFrame([item]));np.testing.assert_array_equal(r['position'],[0.,0.])
    assert r['ledger'].empty

def test_hourly_exit_at_1900_and_entry_requires_exact_next_hour():
    ev=importlib.import_module('c103_events');exe=importlib.import_module('c103_execution')
    b=raw_bars(['2020-01-02 17:50','2020-01-02 18:00','2020-01-02 18:40','2020-01-02 19:00'])
    normalized=importlib.import_module('c103_inputs').normalize(b)
    item=ev.event(0,normalized,b.vremya.iloc[0].normalize(),np.nan,np.nan,hourly=True)
    r=exe.simulate(b,pd.DataFrame([item]));np.testing.assert_array_equal(r['position'],[0.,1.,1.,0.])
    b.loc[1,'vremya']=pd.Timestamp('2020-01-02 18:10')
    np.testing.assert_array_equal(exe.simulate(b,pd.DataFrame([item]))['position'],[0.,0.,0.,0.])

def passage_context():
    inputs=importlib.import_module('c103_inputs');rows=[]
    for day in pd.bdate_range('2020-01-02',periods=35):
        rows.extend(day+pd.to_timedelta(np.arange(12)*10+600,unit='min'))
    b=raw_bars(rows,volume=np.full(len(rows),10.));b.loc[:,'close']=11.
    for day in range(35):
        j=day*12;b.loc[j+6,'close']=9.;b.loc[j+7,'close']=12.
        if day==29:b.loc[j+9,'close']=9. #same-day retouch after30th label cannot create new chance
    ctx=inputs.prepare(b)
    for key,value in dict(P=12.,S1=10.,S2=8.,atr20=2.,vol20=100.,close=12.).items():ctx['days'][key]=value
    ctx['days'].iloc[:20,ctx['days'].columns.get_indexer(['atr20','vol20'])]=np.nan
    return b,ctx

def test_bernoulli_experiences_warm_without_atr_or_trades():
    import c103_independent as own
    ev=importlib.import_module('c103_events');b,ctx=passage_context()
    a=ev.generate(b,'S5-2',context=ctx);o=own.generate(b,'S5-2',context=ctx)
    assert len(a['labels'])==len(o['labels'])==35
    assert list(a['labels'].win)==list(o['labels'].win)==[True]*35
    assert a['fits'].n.iloc[29]==29 and pd.isna(a['fits'].p_hat.iloc[29])
    assert a['fits'].n.iloc[30]==30 and a['fits'].p_hat.iloc[30]==pytest.approx(31/32)
    assert len(a['events'][a['events'].signal_time.dt.normalize()==b.vremya.iloc[29*12].normalize()])==1
    assert not a['events'].eligible.iloc[:30].any()

def test_first_passage_close_timeout_priority_and_highlow_ignored():
    ev=importlib.import_module('c103_events');inputs=importlib.import_module('c103_inputs')
    b=raw_bars(pd.date_range('2020-01-02 16:50',periods=7,freq='10min'))
    b.loc[:,'high']=20.;b.loc[:,'low']=1.;b.loc[:,'close']=9.
    b.loc[6,'close']=12.;bb=inputs.normalize(b)
    active=dict(day=b.vremya.iloc[0].normalize(),bar=0,P=12.,S2=8.)
    assert ev.finish_experience(active,bb,1) is None
    done=ev.finish_experience(active,bb,6)
    assert done['win'] and done['label_end']==pd.Timestamp('2020-01-02 18:00')
    bb.loc[6,'vplus']=0
    assert not ev.finish_experience(active,bb,6)['win']

def test_hour_volume_normalizer_uses_previous200_positive_hours():
    inputs=importlib.import_module('c103_inputs')
    b=raw_bars(pd.date_range('2020-01-01',periods=203*6,freq='10min'))
    q=10.+np.arange(203,dtype=float);q[5]=0
    b.volume=np.repeat(q/6,6)
    actual=inputs.prepare(b)['hours'];positive=q[:202][q[:202]>0]
    assert actual.v.iloc[202]==pytest.approx(np.log(q[202])-np.log(positive[-200:]).mean())
    changed=b.copy();changed.loc[202*6:,'volume']*=100
    np.testing.assert_allclose(actual.v.iloc[:202],inputs.prepare(changed)['hours'].v.iloc[:202],equal_nan=True)

def test_raw_friday_hour_can_train_into_saturday_without_live_entry():
    inputs=importlib.import_module('c103_inputs');exe=importlib.import_module('c103_execution');ev=importlib.import_module('c103_events')
    b=raw_bars(pd.date_range('2020-01-03 23:00',periods=13,freq='10min'))
    h=inputs.prepare(b)['hours'];assert pd.notna(h.y.iloc[0])
    normalized=inputs.normalize(b)
    item=ev.event(5,normalized,b.vremya.iloc[0].normalize(),np.nan,np.nan,hourly=True)
    assert not exe.simulate(b,pd.DataFrame([item]))['position'].any()
    assert not importlib.import_module('c103_independent').execute(b,pd.DataFrame([item])).any()

def test_ols_future_target_mutation_cannot_change_past_coefficients(monkeypatch):
    actual=models().fit_ols
    def wrong(s,hour,signal,cols,window=252):return actual(s,pd.Timestamp('2030-01-01'),pd.Timestamp('2030-01-02'),cols,window)
    monkeypatch.setattr(models(),'fit_ols',wrong)
    with pytest.raises(AssertionError):test_ols_purges_targets_ending_at_or_after_hour_start()

def generated_model_tape(name,hours=350):
    return own_models.synthetic_tape(raw_bars,name,hours)


@pytest.mark.parametrize('name',['S6-1','S6-3'])
def test_trained_raw_tape_recovers_known_coefficients_and_positions(name):
    import c103_independent as own
    ev=importlib.import_module('c103_events');exe=importlib.import_module('c103_execution')
    b=generated_model_tape(name);a=ev.generate(b,name);o=own.generate(b,name)
    ac=a['fits'].loc[a['fits'].coef.notna()].iloc[-1].coef
    oc=o['fits'].loc[o['fits'].coef.notna()].iloc[-1].coef
    expected=[.002,.01,.02] if name=='S6-1' else [.002,.005,-.005,.001]
    np.testing.assert_allclose(ac,expected,rtol=0,atol=1e-8)
    np.testing.assert_allclose(oc,expected,rtol=0,atol=1e-8)
    assert len(a['events'])>0
    np.testing.assert_array_equal(a['events'].signal_bar,o['events'].signal_bar)
    np.testing.assert_array_equal(exe.simulate(b,a)['position'],own.execute(b,o['events']))
    if name=='S6-1':
        when=pd.Timestamp('2020-01-13 12:00')
        assert when in list(a['events'].signal_time)

def test_future_prices_cannot_change_old_learned_coefficients_and_positions():
    ev=importlib.import_module('c103_events');exe=importlib.import_module('c103_execution')
    b=generated_model_tape('S6-1');cut=pd.Timestamp('2020-01-13 15:00')
    changed=b.copy();changed.loc[changed.vremya>=cut,['open','high','low','close']]*=7
    a=ev.generate(b,'S6-1');z=ev.generate(changed,'S6-1')
    before_a=a['fits'][a['fits'].fit_time<cut];before_z=z['fits'][z['fits'].fit_time<cut]
    pd.testing.assert_frame_equal(before_a,before_z)
    p=exe.simulate(b,a)['position'];q=exe.simulate(changed,z)['position']
    np.testing.assert_array_equal(p[b.vremya<cut],q[b.vremya<cut])

def test_forward_units_preserve_prefix_bits_turnover_dividend_ratio_and_time():
    units=importlib.import_module('c103_units')
    b=raw_bars(['2014-12-18 18:00','2015-01-20 10:10'],close=[.00715,.7801],volume=np.array([10000,100],np.int64))
    b.high=b.close+.00001;b.low=b.close-.00001;before=b.copy(deep=True)
    normalized=units.adjust_bars(b,'IRAO')
    pd.testing.assert_frame_equal(b,before)
    for column in ['open','high','low','close','volume']:
        assert b[column].iloc[:1].to_numpy().tobytes()==normalized[column].iloc[:1].to_numpy().tobytes()
        assert b[column].dtype==normalized[column].dtype
    pd.testing.assert_series_equal(b.vremya,normalized.vremya)
    np.testing.assert_allclose(b.close*b.volume,normalized.close*normalized.volume)
    pd.testing.assert_frame_equal(units.adjust_bars(b,'OTHER'),b)
    dividends=pd.DataFrame({'ticker':['IRAO','IRAO'],'last_cum':pd.to_datetime(['2014-12-18','2015-01-20']),'dps':[.0001,.01]})
    adjusted=units.adjust_dividends(dividends)
    assert adjusted.dps.iloc[0]==dividends.dps.iloc[0]
    np.testing.assert_allclose(adjusted.dps/normalized.close,dividends.dps/b.close)

def test_unit_correct_hour_label_keeps_economic_gap_and_label_end():
    inputs=importlib.import_module('c103_inputs');units=importlib.import_module('c103_units')
    times=list(pd.date_range('2014-12-18 17:00',periods=7,freq='10min'))+[pd.Timestamp('2015-01-20 10:10')]
    b=raw_bars(times,close=[.0071]*6+[.00715,.7801]);b.high=b.close+.00001;b.low=b.close-.00001
    n=units.adjust_bars(b,'IRAO');a=inputs.prepare(b)['hours'].iloc[0];z=inputs.prepare(n)['hours'].iloc[0]
    assert a.label_end==z.label_end==pd.Timestamp('2015-01-20 10:10')
    assert z.y==pytest.approx(a.y-np.log(100)) and z.y>0

def test_unit_correct_phase_atr_and_volume_share_one_numeraire():
    inputs=importlib.import_module('c103_inputs');units=importlib.import_module('c103_units')
    times=[]
    for d in pd.bdate_range(end='2014-12-18',periods=25):times.extend([d+pd.Timedelta(hours=10),d+pd.Timedelta(hours=10,minutes=10)])
    times.extend(pd.to_datetime(['2015-01-20 10:10','2015-01-20 10:20','2015-01-21 10:00']))
    b=raw_bars(times,close=[.0071]*(len(times)-3)+[.78,.78,.79],volume=np.array([10000]*(len(times)-3)+[100,100,100]))
    b.high=b.close*1.01;b.low=b.close*.99
    a=inputs.prepare(b);n=inputs.prepare(units.adjust_bars(b,'IRAO'));day=pd.Timestamp('2015-01-20')
    assert n['days'].loc[day,'N']==pytest.approx(a['days'].loc[day,'N']-np.log(100))
    assert n['standard'].loc[day,'volume']==20000
    assert n['days'].loc[pd.Timestamp('2015-01-21'),'atr20']<a['days'].loc[pd.Timestamp('2015-01-21'),'atr20']/50

def test_future_corporate_action_does_not_change_past_coef_or_positions():
    units=importlib.import_module('c103_units');ev=importlib.import_module('c103_events');exe=importlib.import_module('c103_execution')
    b=generated_model_tape('S6-1');cut=pd.Timestamp('2020-01-13 15:00')
    action=dict(ticker='IRAO',effective_timestamp_moscow=str(cut),price_divisor=10,volume_multiplier=10,dividend_divisor=10)
    n=units.adjust_bars(b,'IRAO',actions=[action]);pd.testing.assert_frame_equal(b[b.vremya<cut],n[n.vremya<cut])
    a=ev.generate(b,'S6-1');z=ev.generate(n,'S6-1')
    pd.testing.assert_frame_equal(a['fits'][a['fits'].fit_time<cut],z['fits'][z['fits'].fit_time<cut])
    np.testing.assert_array_equal(exe.simulate(b,a)['position'][b.vremya<cut],exe.simulate(n,z)['position'][n.vremya<cut])

def test_causal_warmup_cut_drops_inherited_partial_series_not_fake_entry():
    inputs=importlib.import_module('c103_inputs')
    t=pd.to_datetime(['2014-12-17','2014-12-18','2015-01-20','2015-01-21','2015-01-22','2015-01-23'])
    p=np.array([0.,.5,.5,.7,0.,1.])
    cut=inputs.cut_warmup(p,t)
    np.testing.assert_array_equal(cut,[0,0,0,0,0,1])
    np.testing.assert_array_equal(cut,importlib.import_module('c103_independent').independent_cut(p,t))
    np.testing.assert_array_equal(p,[0.,.5,.5,.7,0.,1.])

def test_2014_events_can_label_but_never_fill_live_position():
    ev=importlib.import_module('c103_events');exe=importlib.import_module('c103_execution');inputs=importlib.import_module('c103_inputs')
    b=raw_bars(['2014-12-18 11:00','2014-12-18 11:10']);bb=inputs.normalize(b)
    item=ev.event(0,bb,b.vremya.iloc[0].normalize(),12.,8.)
    assert not exe.simulate(b,pd.DataFrame([item]))['position'].any()
    assert not importlib.import_module('c103_independent').execute(b,pd.DataFrame([item])).any()

def test_raw_financial_frame_preserves_total_price_pnl_but_changes_daily_mark():
    inputs=importlib.import_module('c103_inputs');I=importlib.import_module('c_ispolnenie')
    b=raw_bars(['2020-01-03 17:00','2020-01-03 18:00','2020-01-03 20:00','2020-01-04 10:00','2020-01-06 10:00'],close=[100.,110.,121.,133.1,133.1])
    b.open=[100.,100.,110.,121.,133.1];b['den']=b.vremya.dt.normalize()
    b.low=np.minimum(b.open,b.close)*.99;b.high=np.maximum(b.open,b.close)*1.01
    std=b.iloc[[0,1,4]].reset_index(drop=True);p=np.array([0.,1.,0.]);lift=inputs.carry_legacy(std,p,b)
    raw=I.v_dni(b,lift);old=I.v_dni(std,p)
    assert raw.net.sum()==pytest.approx(3*np.log(1.1)-.001)
    assert raw.net.sum()==pytest.approx(old.net.sum())
    assert raw.komissiya.sum()==old.komissiya.sum()==.001
    assert len(raw)==3 and len(old)==2 and raw.eksp.iloc[0]>old.eksp.iloc[0]


@pytest.mark.parametrize('error',[ValueError,KeyboardInterrupt])
def test_durable_start_precedes_failing_callback(tmp_path,error,monkeypatch):
    import csv,json
    runner=importlib.import_module('c103_reproduce');cel=tmp_path/'cel';cel.mkdir()
    outcomes=tmp_path/'outcomes.jsonl'
    synced=[];original_fsync=runner.os.fsync
    def sync(fd):synced.append(fd);return original_fsync(fd)
    monkeypatch.setattr(runner.os,'fsync',sync)
    def fail():
        rows=list(csv.DictReader((cel/'prosmotry_c103_S5.csv').open()))
        assert len(rows)==1 and 'START' in rows[0]['opisanie_ili_pravilo']
        assert 'run_id=test-run' in rows[0]['opisanie_ili_pravilo']
        assert synced #START was flushed and fsynced before callback
        raise error('synthetic failure')
    with pytest.raises(error):
        runner.evaluate('S5-1',fail,{},'S5',cel=cel,outcomes=outcomes,
                        manifests=tmp_path/'manifests',data=tmp_path/'data',
                        provenance_sha='known-provenance',run_id='test-run')
    records=[json.loads(x) for x in outcomes.read_text().splitlines()]
    assert len(records)==1
    assert records[0]['status']==('INTERRUPTED' if error is KeyboardInterrupt else 'ERROR')
    assert records[0]['provenance_sha256']=='known-provenance'
    assert len(synced)>=2 #START plus durable outcome
    assert len(list(csv.DictReader((cel/'prosmotry_c103_S5.csv').open())))==1

def test_durable_previous_success_survives_later_failure(tmp_path,monkeypatch):
    import csv,json,hashlib
    runner=importlib.import_module('c103_reproduce');cel=tmp_path/'cel';cel.mkdir()
    paths=dict(cel=cel,outcomes=tmp_path/'outcomes',manifests=tmp_path/'manifests',data=tmp_path/'data')
    monkeypatch.setattr(runner,'metrics',lambda *a,**k:{'sharpe_ew':1.})
    rez={'dni':pd.DataFrame({'net':[.1]}),'sdelki':pd.DataFrame({'rezultat':[.1]}),'ledger':pd.DataFrame({'fee':[.0005]})}
    runner.evaluate('S5-1',lambda:rez,{},'S5',**paths)
    preserved={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths['data'].rglob('*') if p.is_file()}
    def fail():raise ValueError('later')
    with pytest.raises(ValueError):runner.evaluate('S5-2',fail,{},'S5',**paths)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in preserved.items())
    rows=[json.loads(x) for x in paths['outcomes'].read_text().splitlines()]
    assert [r['status'] for r in rows]==['SUCCESS','ERROR']
    assert len(list(csv.DictReader((cel/'prosmotry_c103_S5.csv').open())))==2
    assert len(list(paths['manifests'].glob('*.json')))==1

def test_check_mode_does_not_create_attempt_records(tmp_path):
    runner=importlib.import_module('c103_reproduce')
    def fail():raise ValueError('check only')
    with pytest.raises(ValueError):
        runner.evaluate('S5-1',fail,{},'S5',check=True,cel=tmp_path/'cel',
                        outcomes=tmp_path/'outcome',data=tmp_path/'data',manifests=tmp_path/'manifest')
    assert not list(tmp_path.iterdir())

def test_four_control_versions_fixed_cut_and_lift(monkeypatch):
    R=importlib.import_module('c103_reproduce');U=importlib.import_module('c103_units')
    old=raw_bars(pd.to_datetime(['2014-12-18 17:00','2015-01-20 10:00','2015-01-20 11:00','2015-01-21 10:00']))
    old['ticker']='IRAO';new=U.adjust_bars(old,'IRAO')
    raw=pd.concat([new.iloc[:2],raw_bars(['2015-01-20 10:30']),new.iloc[2:]],ignore_index=True)
    unmasked=np.array([1.,1.,0.,1.]);cut=np.array([0.,0.,0.,1.]);seen=[]
    def engine(m,op,**kwargs):
        seen.append(m);return {'pozicii':pd.DataFrame({'ticker':['IRAO']*4,'poz':unmasked}),
                              'dni':pd.DataFrame({'marker':[99]})}
    def assembled(m,p):return {'dni':pd.DataFrame({'ticker':['IRAO'],'den':[pd.Timestamp('2015-01-20')],'net':[0.]}),'saved':p}
    monkeypatch.setattr(R.E,'poschitat',engine);monkeypatch.setattr(R,'assemble',assembled)
    monkeypatch.setattr(R,'metrics',lambda m,r,s: {'unmasked': 'pozicii' in r})
    monkeypatch.setattr(R,'frame_summary',lambda m,p,d: list(p['IRAO']))
    o={'bary':{'IRAO':old}};n={'bary':{'IRAO':new}};f={'bary':{'IRAO':raw}}
    result=R.control(f,n,{},'S5',o)
    assert seen[0] is o and seen[1] is n
    assert result['original_unmasked_reference']=={'unmasked':True}
    assert result['legacy_metrics']==result['normalized_standard_metrics']=={'unmasked':False}
    assert result['frame_summary']['original_unmasked']==list(unmasked)
    assert result['frame_summary']['legacy']==result['frame_summary']['normalized_standard']==list(cut)
    assert result['frame_summary']['full_raw']==[0.,0.,0.,0.,1.]

def test_selected_provenance_future_rows_not_hashed():
    R=importlib.import_module('c103_reproduce')
    frame=raw_bars(['2021-12-30 10:00','2030-01-01 10:00'])
    def selected():return {'bary':{'T':frame[frame.vremya<pd.Timestamp('2021-12-31')].copy()}}
    m=selected();a=R.provenance(m,m,{'selected':m}, {})
    frame.loc[1,'close']=-123456.
    m=selected();assert R.provenance(m,m,{'selected':m},{})==a
    frame.loc[0,'close']=123.
    m=selected();assert R.provenance(m,m,{'selected':m},{})['full_market']!=a['full_market']

def test_independent_existing_output_fails_before_market_io(tmp_path,monkeypatch):
    own=importlib.import_module('c103_independent');inputs=importlib.import_module('c103_inputs')
    sentinel=tmp_path/'sentinel';sentinel.write_text('preserved')
    def forbidden():raise AssertionError('market read before output guard')
    monkeypatch.setattr(inputs,'load_markets',forbidden)
    monkeypatch.setattr(sys,'argv',['independent','--out',str(tmp_path),'--author','never-read.json'])
    with pytest.raises(FileExistsError):own.main()
    assert sentinel.read_text()=='preserved' and list(tmp_path.iterdir())==[sentinel]


def test_terminal_first_passage_1750_known_timeout_matches_own():
    ev=importlib.import_module('c103_events');I=importlib.import_module('c103_inputs');own=importlib.import_module('c103_independent')
    b=raw_bars(['2020-01-02 17:40','2020-01-02 17:50'],close=[11.,9.]);ctx=I.prepare(b)
    for key,value in dict(P=12.,S1=10.,S2=8.,atr20=2.,vol20=100.).items():ctx['days'].loc[b.vremya.iloc[0].normalize(),key]=value
    a=ev.generate(b,'S5-2',context=ctx)['labels'];o=own.generate(b,'S5-2',context=ctx)['labels']
    assert list(a.label_end)==list(o.label_end)==[pd.Timestamp('2020-01-02 18:00')]
    assert list(a.win)==list(o.win)==[False]

def test_mutated_same_bar_fill_is_caught_by_known_money_oracle(monkeypatch):
    E=importlib.import_module('c103_execution');original=E.simulate
    def same_bar(*args,**kwargs):
        result=original(*args,**kwargs);result['position']=np.roll(result['position'],-1);return result
    monkeypatch.setattr(E,'simulate',same_bar)
    with pytest.raises(AssertionError):test_entry_gap_not_filtered_and_only_close_barrier_executes_next_open()


def test_mutated_naive_warmup_cut_is_caught_by_control_oracle(monkeypatch):
    R=importlib.import_module('c103_reproduce')
    monkeypatch.setattr(R,'cut_warmup',lambda p,t:np.where(pd.to_datetime(t)>=pd.Timestamp('2015-01-01'),p,0.))
    with pytest.raises(AssertionError):test_four_control_versions_fixed_cut_and_lift(monkeypatch)
