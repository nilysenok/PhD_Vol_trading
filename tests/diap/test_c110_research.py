"""Independent C110 fake-only native/source layer; later blocks extend matrix."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'docs/plany/diap/krugi'),str(ROOT/'scripts/diap')]
import c110_independent_source as S


def history(n=21):
    dates=pd.bdate_range('2021-11-01',periods=n+1);rows=[]
    for j,d in enumerate(dates[:-1]):
        for k in range(1+j%3):
            rows.append(dict(vremya=d+pd.Timedelta(hours=10,minutes=10*k),open=10.,high=11.,low=9.,close=10.,volume=float(1+j%2)))
    return pd.DataFrame(rows),dates[-1]


def bar(date,time,close,volume=100.):
    return dict(vremya=date+pd.Timedelta(time),open=float(close),high=float(close),low=float(close),close=float(close),volume=float(volume))


def fake(n=21,times=('11:00:00',),prices=(14.,),volumes=None):
    h,d=history(n);volumes=[100.]*len(times) if volumes is None else volumes
    extra=pd.DataFrame([bar(d,t,c,v) for t,c,v in zip(times,prices,volumes)])
    return pd.concat([h,extra],ignore_index=True),d


def test_native_ATR14_first16_weightedbar20_vs_A20_Q0_known_domain():
    raw,_=fake(22);ctx=S.prepare(raw);d=ctx['days']
    assert np.isnan(d.A14.iloc[14]) and d.A14.iloc[15]==2.
    assert np.isnan(d.Vbar20.iloc[19]) and np.isfinite(d.Vbar20.iloc[20])
    assert np.isnan(d.A20.iloc[20]) and d.A20.iloc[21]==2.
    std=ctx['standard'];_,dn=S.daily(raw.assign(den=raw.vremya.dt.normalize()))
    past=dn.iloc[:20]
    assert d.Vbar20.iloc[20]==past.volume.sum()/past.nbar.sum()
    assert d.R3.iloc[20]==13.
    assert d.Q0.iloc[20]==np.median(past.volume)


def test_own_native_formulas_match_frozen_native_oracle_only_in_tests():
    import c_urovni as U
    import c_urovni_dop as D
    raw,_=fake(22);ctx=S.prepare(raw);std=ctx['standard'].copy()
    dn=U.dnevnye(std);ur=U.urovni_dnej(dn)
    for own,native in [('A14','atr'),('Vbar20','obem_sr'),('P','P')]:
        assert np.allclose(ctx['days'][own],ur[native],rtol=0,atol=1e-12,equal_nan=True)
    for key in ['S2','S1','P','R1','R2']:std[key]=ur[key].reindex(pd.DatetimeIndex(std.den)).to_numpy()
    oracle=D.matrica_urovnej(std,{'urovni_vid':'klass','urovni_period':'den'})
    assert np.allclose(std.R3,oracle[:,6],rtol=0,atol=1e-12,equal_nan=True)
    assert np.allclose(std.Wstd,U.vwap(std,'den'),rtol=0,atol=1e-12,equal_nan=True)


def test_native_first_event_burn_precedes_common_A20_and_window():
    raw,date=fake(20,('11:00:00','11:10:00','11:20:00'),(14.,10.,14.))
    out=S.generate(S.prepare(raw,'X'),'S5');events=out['events']
    assert len(events)==1 and events.iloc[0].signal_start==date+pd.Timedelta(hours=11)
    assert events.iloc[0].source_id=='B0|S5|X|'+(date+pd.Timedelta(hours=11,minutes=10)).isoformat()
    assert events.iloc[0].quota_burned and not events.iloc[0].common_ready
    assert not events.iloc[0].admission_ready and events.iloc[0].admission_reason=='COMMON_NOT_READY'


def test_before_window_source_burns_later_eligible_cross():
    raw,date=fake(21,('10:00:00','11:00:00','11:10:00'),(14.,10.,14.))
    event=S.generate(S.prepare(raw),'S5')['events']
    assert len(event)==1 and event.iloc[0].signal_start==date+pd.Timedelta(hours=10)
    assert event.iloc[0].common_ready and event.iloc[0].admission_reason=='WINDOW'


def test_unqualified_volume_cross_is_not_burn_then_later_cross_is_selected():
    raw,date=fake(21,('11:00:00','11:10:00','11:20:00'),(14.,10.,14.),(0.,1.,100.))
    event=S.generate(S.prepare(raw),'S5')['events']
    assert len(event)==1 and event.iloc[0].signal_start==date+pd.Timedelta(hours=11,minutes=20)
    assert event.iloc[0].admission_ready


@pytest.mark.parametrize('time,ready',[('17:40:00',True),('17:50:00',False)])
def test_signal_window_S5_excludes_final_boundary(time,ready):
    raw,_=fake(21,(time,),(14.,));event=S.generate(S.prepare(raw),'S5')['events'].iloc[0]
    assert event.window_ready==ready


def test_S6_current_zone_uses_native_previous_zone_and_samebar_VWAP():
    raw,date=fake(21,('10:00:00','11:00:00'),(10.,15.),(100.,100.))
    ctx=S.prepare(raw);event=S.generate(ctx,'S6')['events']
    assert len(event)==1 and event.iloc[0].signal_start==date+pd.Timedelta(hours=11)
    assert event.iloc[0].Wstd==12.5 and event.iloc[0].L_star==13.7
    assert event.iloc[0].admission_ready


def test_raw_premarket_does_not_replace_previous_standard_close():
    raw,date=fake(21,('09:00:00','11:00:00'),(1000.,14.))
    event=S.generate(S.prepare(raw),'S5')['events']
    assert len(event)==1 and event.iloc[0].signal_start==date+pd.Timedelta(hours=11)


@pytest.mark.parametrize('key,value',[('close',np.nan),('volume',-1.),('volume',np.inf)])
def test_defined_source_corruption_is_error_not_missing_readiness(key,value):
    raw,_=fake();raw.loc[len(raw)-1,key]=value
    with pytest.raises(ValueError):S.prepare(raw)


def test_defined_common_corruption_does_not_become_cold_or_retry():
    raw,_=fake(21);ctx=S.prepare(raw);ctx['days'].iloc[-1,ctx['days'].columns.get_loc('Q0')]=np.inf
    with pytest.raises(ValueError):S.generate(ctx,'S5')


def test_bins_equality_lower_and_no_author_source_import():
    assert S.bins([.5,4.,0.,-1.])==[4,4,3,1]
    assert 'c110_source' not in S.__dict__


def train_rows(kind='tie'):
    rows=[]
    for i in range(1000):
        row=[(i//125)%8,(i//125)%8,0 if i<500 else 7,(i*3)%8]
        if kind=='constant':target=0
        elif kind=='long':target=(2**90 if row[0]>=4 else -(2**88))+i%3
        else:target=1000000 if row[0]>=4 else -1000000
        rows.append(dict(bins4=row,target=target))
    return rows


@pytest.mark.parametrize('kind',['tie','long','constant'])
def test_padding_adapter_exact_against_separate_fourfeature_scalar(kind):
    from c110_independent_models import tree_fit
    from c110_independent_scalar import fit_scalar_four
    rows=train_rows(kind);actual=tree_fit(rows,'target')
    expected=fit_scalar_four([r['bins4'] for r in rows],[r['target'] for r in rows])
    assert actual==expected and len(actual['trees'])==32
    assert all(t.get('feature',0)<4 for t in actual['trace'])
    if kind=='long':assert any(abs(t.get('gain_numerator',0))>=2**63 for t in actual['trace'])


def closed_papers(n=1000):
    # Model unit fixture only: full genuine source->closed paper wave is separate.
    return [dict(source_id=f'B0|S5|T|{i}',strategy='S5',ticker='T',
        signal_time=pd.Timestamp('2014-06-01')+pd.Timedelta(minutes=i),
        label_end=pd.Timestamp('2014-06-02')+pd.Timedelta(minutes=i),
        Y=.01,U=1,X4=[.6,4.,0.,0.],defined=True,executed=True) for i in range(n)]


def test_shrink_nested_fractions_empty_cells_and_new_ticker_exact_prior():
    from fractions import Fraction
    from c110_independent_models import fit_one,predict
    rows=closed_papers();snapshot=fit_one(rows,'S5-2','2015-01-01')
    assert snapshot['status']=='VALID'
    model=snapshot['model'];assert Fraction(*model['global_prior'])==1000000
    assert Fraction(*model['cell_prior']['0,0'])==1000000
    assert predict(snapshot,dict(ticker='NEW',X4=[0.,1.,0.,0.]))['accepted']


def test_clean_cold_and_selected_bad_before_minimum_no_future_poisoning():
    from c110_independent_models import fit_one
    rows=closed_papers(999);cold=fit_one(rows,'S5-2','2015-01-01')
    assert cold['status']=='COLD_TRAIN' and cold['model'] is None
    rows[-1]['Y']=np.nan
    with pytest.raises(ValueError):fit_one(rows,'S5-2','2015-01-01')
    rows[-1]['label_end']=pd.Timestamp('2015-01-01')
    assert fit_one(rows,'S5-2','2015-01-01')['n']==998


def test_dual_heads_constant_valid_and_generic_fake2022_strict_cutoff():
    from c110_independent_models import fit_years,predict
    rows=closed_papers();snapshot=fit_years(rows,'S5-1',years=[2022])[2022]
    result=predict(snapshot,dict(ticker='T',X4=[.6,4.,0.,0.]))
    assert result['mode']=='VALID_PAIR' and result['accepted']
    assert result['FY']==result['FU']==1000000
    assert snapshot['trained_models']==2 and snapshot['fit_requests']==2


def test_exact_nested_shrink_nonconstant_global_cell_and_ticker_levels():
    from fractions import Fraction
    from c110_independent_models import fit_one
    rows=closed_papers()
    for i,p in enumerate(rows):
        p['ticker']='A' if i<300 else 'B'
        p['X4']=[0.,1.,0.,0.] if i<500 else [.6,4.,0.,0.]
        p['Y']=(300 if i<300 else 0 if i<500 else -100)*1e-8
    model=fit_one(rows,'S5-2','2015-01-01')['model']
    assert Fraction(*model['global_prior'])==40
    assert Fraction(*model['cell_prior']['0,0'])==Fraction(470,3)
    assert Fraction(*model['theta']['A|0|0'])==Fraction(1585,6)
    assert Fraction(*model['theta']['B|0|0'])==Fraction(470,9)
    assert Fraction(*model['theta']['B|1|1'])==Fraction(-865,9)


def test_S6_zero_volume_zone_transition_still_prevents_later_state_entry():
    raw,date=fake(21,('10:00:00','11:00:00','11:10:00'),(10.,15.,15.),(100.,0.,100.))
    event=S.generate(S.prepare(raw),'S6')['events']
    assert event.empty or not (event.signal_date==date).any()


def test_S6_previous_zone_is_not_reset_at_standard_date_boundary():
    raw,date=fake(21,('10:00:00','11:00:00','11:10:00'),(15.,10.,15.),(100.,100.,100.))
    today=raw.vremya.dt.normalize()==date
    last=np.flatnonzero(~today.to_numpy())[-1]
    raw.loc[last,['high','low','close','volume']]=[15.,10.,15.,100.]
    raw.loc[today & (raw.close==15.),'low']=9.
    event=S.generate(S.prepare(raw),'S6')['events'];today_events=event[event.signal_date==date]
    assert len(today_events)==1
    assert today_events.iloc[0].signal_start==date+pd.Timedelta(hours=11,minutes=10)


def execution_fixture(times,prices,volumes,signal=0):
    b=pd.DataFrame([dict(vremya=pd.Timestamp(t),open=float(p),high=float(p),low=float(p),close=float(p),volume=float(v)) for t,p,v in zip(times,prices,volumes)])
    ctx=S.prepare(b,'T');start=b.vremya.iloc[signal];end=start+pd.Timedelta(minutes=10)
    event=dict(source_id='B0|S5|T|'+end.isoformat(),ticker='T',bar=signal,signal_start=start,
        signal_time=end,signal_date=start.normalize(),L_star=12.,Q0=100.,A20=1.,
        common_ready=True,feature_ready=True,admission_ready=True,X4=[.6,4.,0.,0.])
    return ctx,dict(events=pd.DataFrame([event]))


def test_M3_observed_weekend_clock_overshoot_waits_next_positive_then_nextopen():
    from c110_independent_execution import simulate
    times=['2021-01-08 11:00','2021-01-08 11:10','2021-01-08 18:50',
           '2021-01-09 06:50','2021-01-09 07:00','2021-01-09 07:10','2021-01-09 07:20']
    ctx,gen=execution_fixture(times,[14,5,15,15,15,15,8],[100,100,1000,25,0,1,1])
    out=simulate(ctx,gen,'S5-3')
    assert out['position'].tolist()==[0.,1.,1.,1.,1.,1.,0.]
    assert out['clock'].V.tolist()==[0.,0.,0.,25.,25.,26.,0.]
    assert out['clock'].accepted.tolist()==[False,False,False,True,True,True,False]
    assert out['ledger'].price.tolist()==[5.,8.]
    assert out['ledger'].fee.sum()==.001
    assert out['campaigns'].iloc[0].clock_start_date==pd.Timestamp('2021-01-09')


def test_M3_failed_acceptance_fills_nextopen_not_level_or_testclose():
    from c110_independent_execution import simulate
    ctx,gen=execution_fixture(['2021-01-08 11:00','2021-01-08 11:10','2021-01-09 06:50','2021-01-09 07:00'],[14,15,10,7],[100,100,10,0])
    out=simulate(ctx,gen,'S5-3')
    assert out['position'].tolist()==[0.,1.,1.,0.]
    assert out['ledger'].iloc[-1].price==7. and out['ledger'].iloc[-1].reason=='acceptance_failure'


@pytest.mark.parametrize('time',['2021-01-11 18:00','2021-01-12 08:00'])
def test_M3_due_cap_on_first_postentry_bar_executes_before_its_clock(time):
    from c110_independent_execution import simulate
    ctx,gen=execution_fixture(['2021-01-08 11:00','2021-01-08 11:10',time],[14,15,100],[100,100,0])
    out=simulate(ctx,gen,'S5-3')
    assert out['position'].tolist()==[0.,1.,0.]
    assert out['ledger'].iloc[-1].reason=='cap' and out['campaigns'].iloc[0].V==0.


def test_B0_next_weekday_deadline_not_first_future_tradingday_slot():
    from c110_independent_execution import simulate
    ctx,gen=execution_fixture(['2021-01-08 11:00','2021-01-08 11:10','2021-01-12 08:00'],[14,15,7],[100,100,0])
    out=simulate(ctx,gen,'B0-S5')
    assert out['position'].tolist()==[0.,1.,0.]
    assert out['campaigns'].iloc[0].cap==pd.Timestamp('2021-01-11 10:30')


def test_fresh2015_does_not_inherit_2014_pending_and_cold_never_bypasses_feature():
    from c110_independent_execution import simulate
    ctx,gen=execution_fixture(['2014-12-31 11:00','2014-12-31 11:10','2015-01-01 11:00'],[14,15,16],[100,100,100])
    assert not simulate(ctx,gen,'B0-S5')['position'].any()
    ctx,gen=execution_fixture(['2021-01-08 11:00','2021-01-08 11:10'],[14,15],[100,100])
    gen['events']['feature_ready']=False
    out=simulate(ctx,gen,'S5-1',models={2021:dict(status='COLD_TRAIN',model_id='cold')})
    assert not out['position'].any() and out['decisions'].iloc[0]['mode']=='NO_FEATURE'


def test_whole_teacher_window_full_reference_U_zero_days_tax_and_calendar():
    from c110_independent_papers import whole_teacher
    from c_ispolnenie import v_dni
    times=['2021-01-08 10:50','2021-01-08 11:00','2021-01-08 11:10',
           '2021-01-09 07:00','2021-01-10 07:00','2021-01-11 10:30','2021-01-11 10:40']
    ctx,_=execution_fixture(times,[100,100,100,100,101,101,101],[1]*7)
    raw=ctx['bars'].copy();raw['div']=0.;raw.loc[3,'div']=.01
    calendar=pd.date_range('2021-01-07','2021-01-11');rates=pd.Series(.1,index=calendar)
    window=whole_teacher(raw,calendar,rates,2,5)
    full=whole_teacher(raw,calendar,rates,2,5,full_reference=True)
    assert window['y_exc']==full['y_exc'] and window['ticks']==full['ticks']
    assert window['U']==full['U']==0 # loss/positive-div/positive-price/loss
    x=np.zeros(len(raw));x[2:5]=1.;canonical=v_dni(raw,x)
    actual=window['days'].set_index('den');canonical=canonical.set_index('den')
    for key in ['net','eksp']:assert np.allclose(actual[key],canonical.loc[actual.index,key],rtol=0,atol=1e-14)
    assert actual.loc[pd.Timestamp('2021-01-09'),'dividend']==pytest.approx(.0087)
    # Active exact-zero middle day contributes -1, not positive or inactive.
    raw.loc[3,'div']=0.;raw.loc[4,['open','high','low','close']]=100.
    raw.loc[5:,['open','high','low','close']]=100.
    zero=whole_teacher(raw,calendar,rates,2,5)
    assert zero['U']==-4 and zero['days'].iloc[1].net==0.


def test_unexecuted_and_rightmark_papers_never_become_zero_targets():
    from c110_independent_papers import make_papers
    times=['2021-01-08 11:00','2021-01-08 11:10']
    ctx,gen=execution_fixture(times,[14,15],[100,100])
    gen['events']['bins4']=[S.bins(gen['events'].iloc[0].X4)]
    rates=pd.Series(.1,index=pd.date_range('2021-01-01','2021-01-12'))
    result=make_papers({'T':ctx},{'T':gen},rates)
    sample=result['samples'].iloc[0]
    assert sample.status=='right_mark' and pd.isna(sample.Y) and pd.isna(sample.label_end)
    assert not result['paper_ledger'].empty and result['paper_ledger'].x.iloc[-1]==1.
    gen['events']['admission_ready']=False
    sample=make_papers({'T':ctx},{'T':gen},rates)['samples'].iloc[0]
    assert not sample.executed and pd.isna(sample.Y) and pd.isna(sample.label_end)


@pytest.mark.parametrize('strategy,n,times,prices,volumes',[
    ('S5',20,('11:00:00','11:10:00','11:20:00'),(14.,10.,14.),(100.,1.,100.)),
    ('S5',21,('10:00:00','11:00:00','11:10:00'),(14.,10.,14.),(100.,1.,100.)),
    ('S5',21,('17:50:00',),(14.,),(100.,)),
    ('S6',21,('10:00:00','11:00:00'),(10.,15.),(100.,100.)),
    ('S6',21,('10:00:00','17:00:00'),(10.,15.),(100.,100.)),
    ('S6',21,('10:00:00','11:00:00','11:10:00'),(10.,15.,15.),(100.,0.,100.)),
])
def test_author_native_events_against_own_known_fixtures(strategy,n,times,prices,volumes):
    import c110_source as A
    raw,_=fake(n,times,prices,volumes)
    own=S.generate(S.prepare(raw,'X'),strategy)['events']
    theirs=A.generate(A.prepare(raw,'X'),strategy)['events']
    assert len(own)==len(theirs)
    if own.empty:return
    for key in ['source_id','bar','signal_start','signal_time','signal_date','source_ready','quota_burned','common_ready','admission_ready']:
        assert own[key].tolist()==theirs[key].tolist(),key
    for key in ['A14','Vbar20','C','volume','Wstd','A20','Q0','L_star']:
        assert np.allclose(own[key],theirs[key],rtol=0,atol=1e-12,equal_nan=True),key
    for j in range(4):
        assert np.allclose([row[j] for row in own.X4],theirs[f'x{j}'],rtol=0,atol=1e-12,equal_nan=True)
        assert [row[j] for row in own.bins4]==theirs[f'b{j}'].tolist()



def author_generated(gen):
    rows=[]
    for event in gen['events'].to_dict('records'):
        event=dict(event,strategy=event['source_id'].split('|')[1],reason='ready')
        x=event['X4']
        for j in range(4):event[f'x{j}']=x[j];event[f'b{j}']=S.bins(x)[j]
        rows.append(event)
    return dict(events=pd.DataFrame(rows))


def test_author_M3_reference_positions_fills_and_separate_acceptance_close():
    import c110_source as AS
    import c110_execution as AE
    from c110_independent_execution import simulate
    times=['2021-01-08 11:00','2021-01-08 11:10','2021-01-08 18:50',
           '2021-01-09 06:50','2021-01-09 07:00','2021-01-09 07:10','2021-01-09 07:20']
    ctx,gen=execution_fixture(times,[14,5,15,15,15,15,8],[100,100,1000,25,0,1,1])
    own=simulate(ctx,gen,'S5-3');theirs=AE.simulate(AS.prepare(ctx['bars']),author_generated(gen),'S5-3')
    assert np.array_equal(own['position'],theirs['position'])
    for key in ['bar','old_x','x','delta_x','fee','price','reason']:
        assert own['ledger'][key].tolist()==theirs['ledger'][key].tolist(),key


def test_author_defined_nonfinite_postentry_clock_volume_is_error_not_zero():
    import c110_source as AS
    import c110_execution as AE
    times=['2021-01-08 11:00','2021-01-08 11:10','2021-01-09 06:50','2021-01-09 07:00']
    ctx,gen=execution_fixture(times,[14,15,15,15],[100,100,10,1])
    author=AS.prepare(ctx['bars']);author['bars'].loc[2,'volume']=np.nan
    with pytest.raises(ValueError):AE.simulate(author,author_generated(gen),'S5-3')


@pytest.mark.parametrize('kind',['tie','long','constant'])
def test_public_fourfeature_scientific_model_and_membership_schema_match_author(kind):
    from c110_independent_models import tree_fit
    from c110_independent_public import public_tree
    from c110_trees import fit_integer
    rows=train_rows(kind);actual=public_tree(tree_fit(rows,'target'),rows)
    expected=fit_integer(np.array([r['bins4'] for r in rows]),[r['target'] for r in rows])
    assert actual==expected
    assert all(t.get('feature',0)<4 for t in actual['trace'])
    import json
    import c110_persistence as AP
    frame=AP.frame([dict(leaf=actual['f0']),dict(leaf=None),dict(gain_numerator=2**90)])
    assert AP.exact_string(frame.gain_numerator.iloc[-1])==2**90
    assert json.loads(json.dumps(actual))==actual


def test_author_teacher_cache_is_bound_to_rate_and_global_calendar_not_only_raw():
    from c110_book import SourceCache
    from c110_independent_clock import next_weekday
    raw,date=fake(21,('11:00:00','11:10:00'),(14.,14.))
    exit_date=next_weekday(date,minute=630).normalize()
    raw=pd.concat([raw,pd.DataFrame([bar(exit_date,'10:30:00',15.,100.)])],ignore_index=True)
    dates=pd.DatetimeIndex(sorted(raw.vremya.dt.normalize().unique()))
    rates=pd.Series(.1,index=pd.date_range(dates[0],dates[-1]))
    market=dict(bary={'T':raw},stavka=rates,dni=dates)
    cache=SourceCache();first=cache.teacher(market,'S5','S5-1')
    assert (first['samples'].status=='closed').any()
    changed=dict(market,stavka=rates*2.)
    with pytest.raises(ValueError):cache.teacher(changed,'S5','S5-2')


def test_own_empty_standard_frame_is_warmup_not_bad_reduction():
    raw=pd.DataFrame([bar(pd.Timestamp('2021-01-09'),'07:00:00',10.,1.)])
    ctx=S.prepare(raw)
    assert S.generate(ctx,'S5')['events'].empty


def test_own_teacher_cache_binds_same_rate_and_calendar_as_public_contract():
    from c110_independent_book import SourceCache
    from c110_independent_clock import next_weekday
    raw,date=fake(21,('11:00:00','11:10:00'),(14.,14.))
    exit_date=next_weekday(date,minute=630).normalize()
    raw=pd.concat([raw,pd.DataFrame([bar(exit_date,'10:30:00',15.,100.)])],ignore_index=True)
    dates=pd.DatetimeIndex(sorted(raw.vremya.dt.normalize().unique()))
    rates=pd.Series(.1,index=pd.date_range(dates[0],dates[-1]))
    market=dict(bary={'T':raw},stavka=rates,dni=dates)
    cache=SourceCache();first=cache.teacher(market,'S5','S5-1')
    assert cache.teacher(market,'S5','S5-2') is first
    with pytest.raises(ValueError):cache.teacher(dict(market,stavka=rates*2),'S5','S5-2')


def test_native_reduction_exact_equivalence_on_adversarial_finite_scales():
    import c_urovni as U
    raw,_=fake(40)
    for j in range(len(raw)):
        raw.loc[j,'volume']=1e12+(j%17)*.001
        raw.loc[j,'high']=11.+(j%3)*.1
        raw.loc[j,'low']=9.-(j%2)*.2
    ctx=S.prepare(raw);ur=U.urovni_dnej(U.dnevnye(ctx['standard']))
    for own,native in [('A14','atr'),('Vbar20','obem_sr')]:
        assert np.array_equal(ctx['days'][own].to_numpy(),ur[native].to_numpy(),equal_nan=True)
