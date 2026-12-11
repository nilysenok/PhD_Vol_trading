"""Independent C106 pure definitions/known answers. No market history."""
import importlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from c106_independent_models import price_steps,contact_step,score,allocation


def raw(prices,when='2020-01-03 11:00',volume=1.):
    c=np.asarray(prices,float)
    return pd.DataFrame(dict(vremya=pd.date_range(when,periods=len(c),freq='10min'),open=c,high=c,low=c,close=c,volume=np.broadcast_to(volume,c.shape).astype(float)))


def test_own_gamma_counts20_observed_dates_zero_pairs_and_standard_only():
    pieces=[]
    for j,day in enumerate(pd.bdate_range('2019-01-01',periods=22)):
        b=raw([1e6,100+j,1e9,102+j,2e6],volume=[1,0 if j==5 else 1,0,0 if j==5 else 1,1])
        b.vremya=[day+pd.Timedelta(hours=h,minutes=m) for h,m in [(9,50),(10,0),(10,10),(10,40),(19,0)]]
        pieces.append(b)
    data=pd.concat(pieces,ignore_index=True);g=price_steps(data)
    days=pd.bdate_range('2019-01-01',periods=22)
    assert not g[days[19]]['valid'] and g[days[20]]['gamma']==2.
    assert g[days[20]]['pairs']==19 and g[days[20]]['total']==38.
    assert days[5] in g[days[20]]['dates'] and len(g[days[20]]['dates'])==20
    changed=data.copy();changed.loc[changed.vremya.dt.normalize()>=days[20],['close','volume']]=1e20
    z=price_steps(changed)
    assert z[days[20]]==g[days[20]] # current/future day never calibrates its own zone
    ctx=importlib.import_module('c106_inputs').prepare(data)
    for day in days:
        assert np.isclose(ctx['days'].loc[day,'gamma'],g[day]['gamma'],equal_nan=True)


@pytest.mark.parametrize('prices,phase,n,event',[
    ([12],'WAIT_ABOVE',0,False),([12,12],'ARMED',0,False),
    ([12,12,11],'INSIDE',0,False),([12,12,11,11],'WAIT_ABOVE',1,False),
    ([12,12,11,11,11],'WAIT_ABOVE',1,False),
    ([12,12,10,12,10,12],'DONE',2,True),
    ([12,12,9,12,10,12],'CANCELLED',0,False),
    ([8,8,12,10],'INSIDE',0,False)])
def test_own_contact_full_boundary_table_and_no_initial_cascade(prices,phase,n,event):
    state={};events=[]
    for c in prices:state,e=contact_step(state,c,9.,11.,2);events.append(e)
    assert state['phase']==phase and state['n']==n and events[-1]==event


def test_own_contact_zero_volume_does_not_update_initialization_or_phase():
    state={};out,event=contact_step(state,100.,9.,11.,positive=False)
    assert state=={} and out==dict(phase=None,n=0) and not event
    state,_=contact_step({},12,9,11);state,_=contact_step(state,12,9,11)
    before=dict(state);out,event=contact_step(state,1.,9.,11.,positive=False)
    assert out==state==before and not event


def campaign(expert=1,ticker='T',signal='2014-12-01 11:00',entry=100.,exit=110.,end='2014-12-01 12:00',deltas=(1.,-1.)):
    signal=pd.Timestamp(signal)
    return dict(campaign_id=(expert,ticker,signal.isoformat()),entry_time=signal+pd.Timedelta(minutes=10),exit_time=pd.Timestamp(end) if end else None,entry_price=entry,exit_price=exit,deltas=deltas)


def test_own_shadow_score_known_gross_fee_only_strict_cutoff_and_unit_divisor():
    a=campaign();b=campaign(2,end='2015-01-01 00:00');c=campaign(1,ticker='Q',end=None)
    a['dividend']=100.;a['rate']=100.;a['project_net']=-999.
    result=score([a,b,c],'2015-01-01')
    assert result['G']==pytest.approx((np.log(1.1)-.001)/17) and result['count']==1
    assert result['selected_ids']==[a['campaign_id']]
    assert score([a,b,c],'2015-01-02')['count']==2


def test_own_shadow_scores_sort_by_exit_then_expert_ticker_signal_without_replacing_labels():
    first=campaign(2,ticker='Z',end='2014-12-01 13:00')
    second=campaign(2,ticker='A',end='2014-12-01 12:00')
    third=campaign(1,ticker='Z',end='2014-12-01 12:00')
    result=score([first,second,third],'2015-01-01')
    assert result['selected_ids']==[third['campaign_id'],second['campaign_id'],first['campaign_id']]
    original=score([first,second,third],'2015-01-01')
    future=campaign(exit=1e20,end='2015-01-01 00:00')
    assert score([first,second,third,future],'2015-01-01')==original


def test_own_softmax_no_campaign_prior_cash_and_beta_zero():
    a=allocation([],[],'2015-01-01')
    assert a['alpha']=={0:1/3,1:1/3,2:1/3}
    gain=campaign();b=allocation([gain],[],'2015-01-01')
    q=np.exp((np.log(1.1)-.001)/17)
    assert b['alpha'][1]==pytest.approx(q/(2+q)) and b['alpha'][0]==b['alpha'][2]
    assert allocation([gain],[],'2015-01-01',beta=0)['alpha']==a['alpha']


@pytest.mark.parametrize('bad',[0.,-1.,np.nan,np.inf])
def test_own_closed_shadow_nonfinite_or_nonpositive_is_error_not_fallback(bad):
    row=campaign(exit=bad)
    with pytest.raises(ValueError):allocation([row],[],'2015-01-01')


def score_table(rows):
    return pd.DataFrame([dict(row,ticker=row['campaign_id'][1],signal_time=pd.Timestamp(row['campaign_id'][2]),fees=.0005*sum(abs(x) for x in row['deltas'])) for row in rows])


def test_author_score_matches_known_gross_and_strict_closed_cutoff():
    S=importlib.import_module('c106_score');rows=[campaign(),campaign(ticker='Q',end='2015-01-01')]
    result=S.alpha_days(score_table(rows),pd.DataFrame(),['2015-01-01']).iloc[0]
    expected=allocation(rows,[],'2015-01-01')
    assert result.G1==pytest.approx(expected['G1']) and result.n1==1
    assert result.a1==pytest.approx(expected['alpha'][1]) and result.a0==result.a2


def test_author_future_bad_reward_cannot_invalidate_earlier_alpha_prefix():
    S=importlib.import_module('c106_score');old=campaign();future=campaign(ticker='Q',exit=np.inf,end='2015-01-01')
    result=S.alpha_days(score_table([old,future]),pd.DataFrame(),['2015-01-01']).iloc[0]
    assert result.n1==1 and result.G1==pytest.approx(score([old],'2015-01-01')['G'])
    with pytest.raises(ValueError):S.alpha_days(score_table([old,future]),pd.DataFrame(),['2015-01-02'])


def test_author_score_field_does_not_override_observed_prices_and_fees():
    S=importlib.import_module('c106_score');row=campaign();table=score_table([row]);table['score']=999.
    try:result=S.alpha_days(table,pd.DataFrame(),['2015-01-01']).iloc[0]
    except ValueError:return # inconsistent persisted derived evidence may fail closed
    assert result.G1==pytest.approx(score([row],'2015-01-01')['G'])


@pytest.mark.parametrize('bad',[.5,1.5,-.5])
def test_author_mixture_does_not_truncate_nonunit_shadow_positions(bad):
    M=importlib.import_module('c106_mix_state');state=M.initial_state()
    directive=dict(expert=1,kind='HOLD',campaign_id='A',position=bad,executed=False)
    with pytest.raises(ValueError):M.open_transition(state,[directive],{0:1/3,1:1/3,2:1/3},pd.Timestamp('2020-01-03 11:10'))


def test_author_union_midnight_event_burns_raw_signal_date_only():
    M=importlib.import_module('c106_mix_state');alpha={0:1/3,1:1/3,2:1/3};state=M.initial_state()
    batch=[dict(expert=1,campaign_id='late',signal_date=pd.Timestamp('2020-01-02'),potential=True,entry_eligible=False)]
    first=M.admit_intents(state,batch,alpha,pd.Timestamp('2020-01-03'))
    assert first['state']['union_day']==pd.Timestamp('2020-01-02') and not any(first['intents'].values())
    next_=[dict(expert=2,campaign_id='new',signal_date=pd.Timestamp('2020-01-03'),potential=True,entry_eligible=True)]
    second=M.admit_intents(first['state'],next_,alpha,pd.Timestamp('2020-01-03 11:10'))
    assert second['intents'][2] and second['state']['union_day']==pd.Timestamp('2020-01-03')


def pattern(values):
    return [dict(kind=kind,value=float(price),center_bar=2*i+1,confirmation_bar=2*i+3) for i,(kind,price) in enumerate(zip(['low','high','low','high','low'],values))]


def test_own_ihs_is_not_rising_lows_triangle_and_historical_vwap_is_frozen():
    from c106_independent_patterns import ihs
    falling=pattern([100,101,98,101,100]);rising=pattern([100,103,101,103,102])
    accepted=ihs(falling,'S5',P=105.,S1=99.)
    assert accepted['B']==101 and accepted['stop']==98 and accepted['target']==105
    assert ihs(rising,'S5',P=105.,S1=99.) is None
    w=np.full(20,102.);counts=np.arange(20)+1
    v=ihs(falling,'S6',vwap=w,positive_count=counts)
    assert v['target']==102
    w[6:]=1e8
    assert ihs(falling,'S6',vwap=w,positive_count=counts)['target']==102 # headbar5, not confirmation
    counts[5]=5
    assert ihs(falling,'S6',vwap=w,positive_count=counts) is None


@pytest.mark.parametrize('values',[[100,101,98,105,100],[100,101,98,101,104],[100,101,100,101,100]])
def test_own_ihs_shoulder_high_symmetry_and_strict_head(values):
    from c106_independent_patterns import ihs
    assert ihs(pattern(values),'S5',P=110.,S1=99.) is None


def test_own_softmax_extreme_finite_score_has_explicit_zero_not_epsilon():
    rows=[campaign(ticker=str(i),entry=1.,exit=1e300) for i in range(34)]
    result=allocation(rows,[],'2015-01-01')
    assert np.isfinite(result['G1']) and result['alpha']=={0:0.,1:1.,2:0.}


def test_author_contact_matches_own_one_branch_reducer_including_equalities():
    C=importlib.import_module('c106_contacts');prices=[12,12,11,11,11,12,10,12]
    own={};phase='WAIT_ABOVE';count=0
    for i,close in enumerate(prices):
        own,event=contact_step(own,close,9,11,2)
        if i==0:assert own['phase']==phase;continue
        phase,count,hit=C.contact_step(phase,count,close,9,11,2)
        assert own['phase']==('DONE' if phase=='EVENT' else phase) and own['n']==count and event==hit


def directive(expert,kind='ENTRY',identity='A',position=1,intent=True,time='2020-01-03 12:00',executed=True):
    time=pd.Timestamp(time);start=time-pd.Timedelta(minutes=10)
    return dict(expert=expert,kind=kind,campaign_id=identity,position=position,executed=executed,
                entry_time=time if kind=='ENTRY' else None,admission_intent=intent,
                signal_start=start,signal_date=start.normalize(),positive_signal=True,entry_eligible=True,
                cap=start.normalize()+pd.Timedelta(hours=18))


def open_pair(state,directives,alpha,time='2020-01-03 12:00',div_ban=False,cap_due=False):
    from c106_independent_mix import transition
    M=importlib.import_module('c106_mix_state');before=__import__('copy').deepcopy(state)
    a=M.open_transition(state,directives,alpha,pd.Timestamp(time),div_ban,cap_due)
    o,turn=transition(state,directives,alpha,pd.Timestamp(time),div_ban,cap_due)
    assert state==before and a['state']==o and a['turnover']==pytest.approx(turn,abs=1e-14)
    return a


def test_simultaneous_expert_entries_net_one_actual_fractional_transition():
    M=importlib.import_module('c106_mix_state');alpha={0:.4,1:.4,2:.2}
    rows=[directive(1,identity='A'),directive(2,identity='B')]
    a=open_pair(M.initial_state(),rows,alpha)
    assert a['target']==pytest.approx(.6) and a['turnover']==pytest.approx(.6)
    assert a['state']['participants']=={1:'A',2:'B'} and a['state']['blocked_day'] is None
    b=open_pair(M.initial_state(),list(reversed(rows)),alpha)
    assert b['state']==a['state']


def test_opposing_shadow_flows_net_without_intermediate_actual_zero():
    M=importlib.import_module('c106_mix_state');state=M.initial_state();state.update(x=.4,participants={1:'A',2:None})
    rows=[directive(1,'EXIT','A',position=0),directive(2,identity='B')]
    result=open_pair(state,rows,{0:.4,1:.4,2:.2})
    assert result['target']==.2 and result['turnover']==.2 and result['state']['blocked_day'] is None
    assert .0005*result['turnover']==.0001 and .0005*(1+1)==.001


def test_div_increase_rejects_all_new_masks_preserves_survivor_without_later_retry():
    M=importlib.import_module('c106_mix_state');state=M.initial_state();state.update(x=.4,participants={1:'A',2:None})
    alpha={0:.4,1:.4,2:.2};rows=[directive(1,'HOLD','A',intent=False,executed=False),directive(2,identity='B')]
    a=open_pair(state,rows,alpha,div_ban=True)
    assert a['target']==.4 and a['turnover']==0 and a['state']['participants']=={1:'A',2:None}
    hold=[directive(1,'HOLD','A',intent=False,executed=False),directive(2,'HOLD','B',intent=False,executed=False)]
    b=open_pair(a['state'],hold,alpha,time='2020-01-03 12:10')
    assert b['target']==.4 and b['state']['participants'][2] is None


def test_div_rejected_new_weight_after_old_exit_causes_fullclose_and_block():
    M=importlib.import_module('c106_mix_state');state=M.initial_state();state.update(x=.2,participants={1:'A',2:None})
    a=open_pair(state,[directive(1,'EXIT','A',0),directive(2,identity='B')],{0:.3,1:.2,2:.5},div_ban=True)
    assert a['target']==0 and a['state']['participants']=={1:None,2:None}
    assert a['state']['blocked_day']==pd.Timestamp('2020-01-03')


def test_2014_union_cannot_create_actual_pending_even_after_midnight():
    M=importlib.import_module('c106_mix_state');alpha={0:1/3,1:1/3,2:1/3}
    for when,day in [('2014-12-01 11:10','2014-12-01'),('2015-01-01','2014-12-31')]:
        batch=[dict(expert=1,campaign_id='old',potential=True,entry_eligible=True,signal_date=pd.Timestamp(day))]
        a=M.admit_intents(M.initial_state(),batch,alpha,pd.Timestamp(when))
        assert not any(a['intents'].values()) and a['state']['x']==0


def test_first_union_group_reject_burns_later_events_but_atomic_partial_group_allowed():
    M=importlib.import_module('c106_mix_state');alpha={0:.4,1:.4,2:.2}
    first=[dict(expert=1,campaign_id='early',potential=True,entry_eligible=False)]
    a=M.admit_intents(M.initial_state(),first,alpha,pd.Timestamp('2020-01-03 10:30'))
    later=[dict(expert=2,campaign_id='late',potential=True,entry_eligible=True)]
    assert not any(M.admit_intents(a['state'],later,alpha,pd.Timestamp('2020-01-03 11:10'))['intents'].values())
    together=first+later
    b=M.admit_intents(M.initial_state(),together,alpha,pd.Timestamp('2020-01-03 11:10'))
    assert b['intents']=={1:False,2:True}


def known_context(data,gamma=1.,P=10.,S1=8.,R1=15.):
    C=importlib.import_module('c106_inputs');ctx=C.prepare(data,ticker='T')
    for day in ctx['days'].index:
        for key,value in dict(P=P,S1=S1,R1=R1,atr20=2.,vol20=20.,gamma=gamma).items():ctx['days'].loc[day,key]=value
    ctx['gamma']=np.full(len(data),gamma)
    return ctx


@pytest.mark.parametrize('name',['S5-1','S6-1'])
def test_positive_ihs_source_delayed_arm_then_cross(name):
    S=importlib.import_module('c106_spec')
    prices=[110]*6+[101,100.5,100,100.25,100.5,100.75,101,100.25,99.5,98.75,98,98.75,99.5,100.25,101,100.75,100.5,100.25,100,100.25,100.5,100.75,101.2,101.5]
    data=raw(prices,when='2020-01-03 10:00');ctx=known_context(data,P=105.,S1=99.,R1=110.)
    made=S.generate(data,name,context=ctx,ticker='T');events=made['events']
    assert events.bar.tolist()==[28] and events.price_guard.all()
    row=events.iloc[0];assert row.stop==98 and row.B==101 and row.signal_time==data.vremya.iloc[28]+pd.Timedelta(minutes=10)
    assert row.target==(105. if name=='S5-1' else pytest.approx(ctx['vwap'][16]))
    arms=made['aux']['patterns'].query("action=='arm'")
    assert arms.bar.tolist()==[26] and len(arms)==1
    from c106_independent_signals import generate
    own=generate(data,name,context=ctx)['events']
    keys=['bar','signal_time','source_id','target','stop','price_guard']
    pd.testing.assert_frame_equal(events[keys],own[keys],check_dtype=False)


@pytest.mark.parametrize('name',['S5-2','S6-2'])
def test_positive_contact_source_second_bounce_and_frozen_initialization(name):
    S=importlib.import_module('c106_spec');prices=[10]*6+[12,10,12,10,12,12]
    data=raw(prices);ctx=known_context(data)
    made=S.generate(data,name,context=ctx,ticker='T');events=made['events']
    assert events.bar.tolist()==[10] and events.price_guard.all()
    event=events.iloc[0];assert event.Z==10 and event.gamma==1 and event.stop==9
    assert event.target==(15 if name=='S5-2' else 13)
    init=made['aux']['contacts'].query("action=='initialize'").bar.tolist()
    assert init==([0] if name=='S5-2' else [5])
    from c106_independent_signals import generate
    own=generate(data,name,context=ctx)['events']
    keys=['bar','signal_time','source_id','target','stop','price_guard']
    pd.testing.assert_frame_equal(events[keys],own[keys],check_dtype=False)


def test_author_gamma_nonfinite_positive_pair_not_silently_removed():
    C=importlib.import_module('c106_inputs');pieces=[]
    for j,day in enumerate(pd.bdate_range('2019-01-01',periods=21)):
        b=raw([100.,101.,102.],when=day+pd.Timedelta(hours=10))
        if j==5:b.loc[1,'close']=np.nan
        pieces.append(b)
    data=pd.concat(pieces,ignore_index=True);expected=price_steps(data)
    try:ctx=C.prepare(data)
    except ValueError:return # explicit source data-error is fail-closed
    day=pd.bdate_range('2019-01-01',periods=21)[-1]
    assert not expected[day]['valid'] and not np.isfinite(ctx['days'].loc[day,'gamma'])


def unit_events(rows):
    return dict(ticker='T',events=pd.DataFrame(rows))


def shadow_pair(data,events,year=2014):
    from c106_independent_execution import simulate
    X=importlib.import_module('c106_execution');a=X.simulate(data,events,year);o=simulate(data,events,year)
    np.testing.assert_array_equal(a['position'],o['position'])
    columns=['bar','timestamp','old_x','x','delta_x','fee','price','campaign_id','execution_id']
    pd.testing.assert_frame_equal(a['ledger'].reindex(columns=columns),o['ledger'].reindex(columns=columns),check_dtype=False)
    return a,o


def alpha_table(data,a0=.4,a1=.4,a2=.2):
    return pd.DataFrame([dict(day=d,cutoff=d,a0=a0,a1=a1,a2=a2) for d in pd.DatetimeIndex(data.vremya.dt.normalize().unique())])


def test_dual_warmup_carry_does_not_block_fresh_standalone2015():
    data=raw([100]*5)
    data.vremya=pd.to_datetime(['2014-12-30 11:00','2014-12-30 11:10','2015-01-05 11:00','2015-01-05 11:10','2015-01-05 11:20'])
    events=unit_events([dict(bar=0,stop=90.,target=110.),dict(bar=2,stop=90.,target=110.)]);before=events['events'].copy(deep=True)
    real,ownreal=shadow_pair(data,events,2015);shadow,ownshadow=shadow_pair(data,events,2014)
    np.testing.assert_array_equal(real['position'],[0,0,0,1,1]);np.testing.assert_array_equal(shadow['position'],[0,1,0,0,0])
    assert not shadow['decisions'].iloc[-1].entry_requested and real['decisions'].iloc[-1].entry_requested
    assert shadow['campaigns'].execution_id.iloc[0].startswith('shadow2014|')
    assert real['campaigns'].execution_id.iloc[0].startswith('standalone2015|')
    pd.testing.assert_frame_equal(events['events'],before)


@pytest.mark.parametrize('strategy',['S5','S6'])
def test_positive_mixture_actual_netting_of_two_shadow_books(strategy):
    from c106_independent_mixture import simulate
    M=importlib.import_module('c106_mixture');data=raw([100,100,110,110,110])
    one=unit_events([dict(bar=0,source_id=strategy+'-1|T|A',stop=90.,target=105.)])
    two=unit_events([dict(bar=2,source_id=strategy+'-2|T|B',stop=90.,target=120.)])
    a1,o1=shadow_pair(data,one);a2,o2=shadow_pair(data,two);weights=alpha_table(data)
    a=M.simulate(data,a1,a2,weights);o=simulate(data,o1,o2,weights)
    np.testing.assert_allclose(a['position'],[0,.4,.4,.2,.2],rtol=0,atol=1e-14)
    np.testing.assert_allclose(a['position'],o['position'],rtol=0,atol=1e-14)
    assert a['ledger'].bar.tolist()==[1,3] and a['ledger'].fee.sum()==pytest.approx(.0003)
    assert a['campaigns'].shape[0]==1 and pd.isna(a['campaigns'].exit_time.iloc[0])
    assert a['masks'].participant1.iloc[3] is None and a['masks'].participant2.iloc[3]==two['events'].source_id.iloc[0]


def ihs_raw():
    return raw([110]*6+[101,100.5,100,100.25,100.5,100.75,101,100.25,99.5,98.75,98,98.75,99.5,100.25,101,100.75,100.5,100.25,100,100.25,100.5,100.75,101.2,101.5],when='2020-01-03 10:00')


@pytest.mark.parametrize('name',['S5-1','S6-1','S5-2','S6-2'])
def test_source_events_are_prefix_invariant_no_future_fill_filter(name):
    S=importlib.import_module('c106_spec');data=ihs_raw() if name.endswith('1') else raw([10]*6+[12,10,12,10,12,12])
    kwargs=dict(P=105.,S1=99.,R1=110.) if name.endswith('1') else {}
    full=S.generate(data,name,context=known_context(data,**kwargs))['events']
    fields=['bar','signal_time','source_id','target','stop','price_guard']
    for stop in range(1,len(data)+1):
        prefix=data.iloc[:stop].copy();made=S.generate(prefix,name,context=known_context(prefix,**kwargs))['events']
        expected=full[full.bar<stop]
        pd.testing.assert_frame_equal(made[fields].reset_index(drop=True),expected[fields].reset_index(drop=True),check_dtype=False)


@pytest.mark.parametrize('damage',['gap','tie','zero'])
def test_ihs_strict_confirmation_rejects_missing_tie_or_zero_window(damage):
    S=importlib.import_module('c106_spec');data=ihs_raw()
    if damage=='gap':data=data.drop(index=25).reset_index(drop=True)
    elif damage=='tie':data.loc[23,'close']=100.
    else:data.loc[25,'volume']=0.
    made=S.generate(data,'S5-1',context=known_context(data,P=105.,S1=99.,R1=110.))
    assert made['events'].empty


def test_ihs_cross_previous_positive_skips_zero_price_and_historical_vwap_not_reanchored():
    S=importlib.import_module('c106_spec');data=ihs_raw();data.loc[27,'volume']=0.;data.loc[27,'close']=2000.
    data.loc[17:26,'volume']=1e6
    ctx=known_context(data,P=105.,S1=99.,R1=110.)
    events=S.generate(data,'S6-1',context=ctx)['events'];assert len(events)==1;event=events.iloc[0]
    assert event.bar==28 and event.target==pytest.approx(ctx['vwap'][16]) and event.price_guard


@pytest.mark.parametrize('kind',['late','nextdate','div','zero_stop','gap_stop'])
def test_dual_common_execution_next_open_and_price_exit_edges(kind):
    data=raw([100,100,100,100]);events=unit_events([dict(bar=0,stop=90.,target=110.)])
    if kind=='late':data.vremya=pd.date_range('2020-01-03 17:50',periods=4,freq='10min')
    elif kind=='nextdate':data.vremya=pd.to_datetime(['2020-01-03 11:00','2020-01-06 10:00','2020-01-06 10:10','2020-01-06 10:20'])
    elif kind=='div':data['zapret_div']=[False,True,False,False]
    elif kind=='zero_stop':data.loc[1,'close']=1.;data.loc[1,'volume']=0.
    else:data.loc[1,['open','close']]=[1.,2.]
    a,o=shadow_pair(data,events,2015)
    expected=[0,0,0,0] if kind in ('late','nextdate','div') else [0,1,1,1] if kind=='zero_stop' else [0,1,0,0]
    np.testing.assert_array_equal(a['position'],expected)
    fee=0. if a['ledger'].empty else a['ledger'].fee.sum()
    assert fee==(0. if kind in ('late','nextdate','div') else .0005 if kind=='zero_stop' else .001)


@pytest.mark.parametrize('mutant',['contacts','future_score','old_hold','historical_vwap'])
def test_real_injected_c106_mutants_are_detected(monkeypatch,mutant):
    if mutant=='contacts':
        C=importlib.import_module('c106_contacts');original=C.contact_step
        def cascade(state,n,c,lo,up,k):
            s,n,hit=original(state,n,c,lo,up,k)
            if not hit:return original(s,n,c,lo,up,k)
            return s,n,hit
        monkeypatch.setattr(C,'contact_step',cascade)
        with pytest.raises(AssertionError):test_author_contact_matches_own_one_branch_reducer_including_equalities()
    elif mutant=='future_score':
        S=importlib.import_module('c106_score');original=S.alpha_days
        monkeypatch.setattr(S,'alpha_days',lambda x,y,days,*a,**k:original(x,y,[pd.Timestamp(d)+pd.Timedelta(days=1) for d in days],*a,**k))
        with pytest.raises(AssertionError):test_author_score_matches_known_gross_and_strict_closed_cutoff()
    elif mutant=='old_hold':
        M=importlib.import_module('c106_mix_state');original=M.proposed_participants
        def join(state,directives,*a,**k):
            p,added,u,journal=original(state,directives,*a,**k)
            for d in directives:
                if d['kind']=='HOLD' and d['position']==1:p[d['expert']]=d['campaign_id']
            return p,added,u,journal
        monkeypatch.setattr(M,'proposed_participants',join)
        with pytest.raises(AssertionError):test_div_increase_rejects_all_new_masks_preserves_survivor_without_later_retry()
    else:
        P=importlib.import_module('c106_patterns');original=P.pattern_arm
        def reanchor(sequence,ctx,name,day,bar):
            import copy
            altered=copy.deepcopy(ctx)
            if len(sequence)>=3:altered['vwap'][sequence[-3]['center_bar']]=ctx['vwap'][bar]
            return original(sequence,altered,name,day,bar)
        monkeypatch.setattr(P,'pattern_arm',reanchor)
        with pytest.raises(AssertionError):test_ihs_cross_previous_positive_skips_zero_price_and_historical_vwap_not_reanchored()


def test_actual_fractional_book_known_gaps_dividend_net_fees_and_one_whole_series():
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/diap'))
    I=importlib.import_module('c_ispolnenie')
    from c103_book_journals import financial_rows,daily_and_series
    b=raw([100,100,110,121,121]);b.open=[100,100,110,121,121]
    b['den']=b.vremya.dt.normalize();b['div']=[0.,0.,.01,0.,0.]
    p=np.array([0.,.4,.4,.2,0.]);project=I.v_dni(b,p)
    own,trades=daily_and_series(financial_rows(b,p,'T'))
    expected=.8*np.log(1.1)+.4*.01*.87-.0004 # raw div input is gross; tax once in book
    assert project.net.sum()==pytest.approx(expected,abs=1e-14) and own.net.sum()==pytest.approx(expected,abs=1e-14)
    assert project.komissiya.sum()==pytest.approx(.0004) and own.komissiya.sum()==pytest.approx(.0004)
    assert len(trades)==1 and trades[0]['profit']==pytest.approx(expected,abs=1e-14)
    actual=I.sdelki_iz_pozicij({'T':b},{'T':p},{'T':np.zeros(len(b),np.int8)})
    assert len(actual)==1 and actual.rezultat.sum()==pytest.approx(expected,abs=1e-14)
    first=I.v_dni(b,np.array([0.,1.,1.,0.,0.]));second=I.v_dni(b,np.array([0.,0.,0.,1.,0.]))
    weighted_shadow=.4*first.net.sum()+.2*second.net.sum()
    assert project.net.sum()-weighted_shadow==pytest.approx(.0002,abs=1e-14)


def test_public_production_verify_8attempts14views_without_loader(tmp_path,monkeypatch):
    from c106_independent_fixture import production,nominal_source
    R=importlib.import_module('c106_reproduce');path=production(tmp_path,monkeypatch,nominal_source())
    def forbidden(*a,**k):raise AssertionError('history/policy call during saved verify')
    monkeypatch.setattr(importlib.import_module('c106_spec'),'generate',forbidden)
    result=R.verify_artifacts(path)
    assert result['attempts']==8 and result['saved_money_views']==14 and result['historical_reruns']==0


@pytest.mark.parametrize('name,kind',[('S5-1','shadow_drop'),('S5-1','directives_drop'),('S5-3','mask_drop'),('S5-3','expert_drop'),('S5-3','alpha_drop'),('S5-3','alpha_bad'),('S5-3','phantom_participant'),('S5-3','coherent_wrong_score'),('S5-3','ledger_missing'),('S5-3','trace_money')])
def test_sealed_production_requires_complete_dual_mask_alpha_evidence(tmp_path,monkeypatch,name,kind):
    from c106_independent_fixture import production,nominal_source
    path=production(tmp_path,monkeypatch,nominal_source(),(name,'primary',kind))
    with pytest.raises(ValueError):importlib.import_module('c106_reproduce').verify_artifacts(path)


@pytest.mark.parametrize('name,view',[(f'{s}-{n}','primary') for s in ('S5','S6') for n in (1,2,3)]+[(f'control_{s}',v) for s in ('S5','S6') for v in ('original_unmasked_standard','original_cut_standard','normalized_cut_standard','normalized_cut_fullraw')])
@pytest.mark.parametrize('kind',['empty','partial'])
def test_production_no_empty_partial_metric_skip_for_any14_view(tmp_path,monkeypatch,name,view,kind):
    from c106_independent_fixture import production,nominal_source
    path=production(tmp_path,monkeypatch,nominal_source(),(name,view,kind))
    with pytest.raises(ValueError):importlib.import_module('c106_reproduce').verify_artifacts(path)


@pytest.mark.parametrize('case',['cap_alpha','cap_pending','zero_alpha','prefix_dual_mix','runner_guards'])
def test_additional_independent_c106_edges(tmp_path,monkeypatch,case):
    getattr(importlib.import_module('c106_independent_edges'),'check_'+case)(tmp_path,monkeypatch)


@pytest.mark.parametrize('failed',[False,True])
def test_own_real_cli_toy_models_and_durable_failed_lifecycle(tmp_path,monkeypatch,failed):
    import json
    from c106_independent_runner_fixture import invoke
    out=invoke(tmp_path,monkeypatch,failed);logs=[json.loads(x) for x in (out/'outcomes.jsonl').read_text().splitlines()]
    if failed:
        assert [x['status'] for x in logs].count('SUCCESS')==3 and logs[-1]['status']=='ERROR'
        assert (out/'RUN_ERROR.json').is_file() and all((out/k).is_file() for k in logs[-1]['files'])
        B=importlib.import_module('c104_independent_book');assert all(B.sha(out/k)==digest for k,digest in logs[-1]['files'].items())
        import hashlib;assert hashlib.sha256((out/'outcomes.jsonl').read_bytes()[:logs[-1]['lifecycle_prefix_size']]).hexdigest()==logs[-1]['lifecycle_prefix_sha256']
    else:
        assert len(logs)==16 and sum(x['status']=='SUCCESS' for x in logs)==8
        result=json.loads((out/'result.json').read_text());assert len(result['callbacks'])==8
        for name,value in result['callbacks'].items():
            if not name.startswith('control'):
                assert np.load(out/name/'primary/T00_position.npy').max()>0
        assert importlib.import_module('c104_independent_book').verify_own(out)['status']=='OWN_COMPLETE'
