"""Independent C105 pure/toy oracles; no real market inputs."""
import importlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))


def model():return importlib.import_module('c105_models')


def episodes(n=60,g0=.01,g1=.02):
    values=[]
    for i in range(n):
        start=pd.Timestamp('2018-01-01')+pd.Timedelta(days=i)
        values.append(dict(episode_id=('T',start),signal_time=start+pd.Timedelta(hours=10,minutes=50),entry_time=start+pd.Timedelta(hours=11),label_end=start+pd.Timedelta(hours=11,minutes=30),prices=[100.,100*np.exp(g0),100*np.exp(g0+g1)],transitions=[dict(k=0,b=1,g=g0,next_b=2,terminal=False),dict(k=1,b=2,g=g1,next_b=None,terminal=True)]))
    return values


def test_forward_hmm_known_answers_ties_zero_volume_and_no_input_mutation():
    M=model();s=M.hmm_step({},100.);assert s==dict(price=100.,sign=None,pi=.5,n=0)
    s=M.hmm_step(s,101.);assert s['sign']==1 and s['pi']==.5 and s['n']==0
    before=dict(s);z=M.hmm_step(s,102.);assert s==before and z['pi']==pytest.approx(.8) and z['n']==1
    q=M.hmm_step(z,103.);assert q['pi']==pytest.approx(.616/.662) and q['n']==2
    assert M.hmm_step(q,103.)==q and M.hmm_step(q,-999.,positive=False)==q


def test_same_endpoint_different_sign_order_changes_posterior_and_own_agrees():
    from c105_independent_models import sign_step
    histories=[]
    for path in [[100,101,102,103,104,105,106,107,108,109],[100,103,101,104,102,105,103,106,104,109]]:
        a=o={};saved=[]
        for c in path:
            a=model().hmm_step(a,c);o=sign_step(o,c);saved.append(dict(a))
            assert a['sign']==o['sign'] and a['n']==o['n'] and a['pi']==pytest.approx(o['pi'],abs=1e-14)
        histories.append(a)
    assert histories[0]['price']==histories[1]['price']==109 and histories[0]['pi']!=histories[1]['pi']
    assert histories[0]['n']==8 and histories[0]['pi']>.9


def test_fixed_hmm_has_no_backward_rewrite_or_cross_ticker_state_pool():
    paths=[[100,101,102,101,103],[100,101,102,99,98]];streams=[]
    for path in paths:
        state={};old=[]
        for c in path:state=model().hmm_step(state,c);old.append(state)
        streams.append(old)
    assert streams[0][:3]==streams[1][:3]
    first=model().hmm_step({},10.);second=model().hmm_step({},20.);model().hmm_step(first,11.)
    assert first['price']==10. and second==dict(price=20.,sign=None,pi=.5,n=0)


@pytest.mark.parametrize('z,expected',[(-.01,0),(0.,1),(.249,1),(.25,2),(.499,2),(.5,3)])
def test_price_cell_exact_boundaries(z,expected):assert model().price_bin(10+2*z,10,2)==expected


def test_bellman_known_backward_values_zero_cells_and_independent_recursion():
    from c105_independent_models import stopping_policy
    eps=episodes();a=model().fit_bellman(eps,'2019-01-01');o=stopping_policy(eps,'2019-01-01')
    assert a['valid'] and o['valid'];np.testing.assert_allclose(a['Q'],o['Q'],rtol=0,atol=1e-14)
    assert a['Q'][1,2]==pytest.approx(.02) and a['Q'][0,1]==pytest.approx(.03)
    assert a['n'][0,1]==60 and a['n'][1,2]==60 and a['Q'][0,0]==a['V'][0,0]==0
    assert not a['n'][2:].any() and not a['Q'][2:].any()


def test_zero_reward_is_counted_and_unsupported_cell_does_not_invalidate_fit():
    eps=episodes(g0=0.,g1=0.);a=model().fit_bellman(eps,'2019-01-01')
    assert a['valid'] and a['n'][0,1]==60 and not a['Q'].any()
    for e in eps[:3]:e['transitions'][0]['b']=3;e['transitions'][0]['g']=.9
    a=model().fit_bellman(eps,'2019-01-01')
    assert a['valid'] and a['n'][0,3]==3 and a['Q'][0,3]==a['V'][0,3]==0


def test_cold_min60_closed_whole_labels_and_strict_midnight_purge():
    assert not model().fit_bellman(episodes(59),'2019-01-01')['valid']
    eps=episodes(62);eps[-1]['label_end']=pd.Timestamp('2019-01-01 06:00');eps[-2]['label_end']=pd.Timestamp('2019-01-01')
    a=model().fit_bellman(eps,'2019-01-01 07:00')
    assert a['valid'] and len(a['selected_ids'])==60 and a['fit_time']==pd.Timestamp('2019-01-01')
    assert max(a['label_ends'])<pd.Timestamp('2019-01-01')
    eps[-1]['label_end']=None;eps[-2]['label_end']=pd.NaT
    assert model().fit_bellman(eps,'2019-01-01')['selected_ids']==a['selected_ids']


@pytest.mark.parametrize('bad',['price_nan','price_zero','reward_inf'])
def test_selected_bad_episode_invalidates_without_old_replacement(bad):
    eps=episodes(121)
    if bad=='price_nan':eps[-1]['prices'][0]=float('nan')
    elif bad=='price_zero':eps[-1]['prices'][0]=0.
    else:eps[-1]['transitions'][0]['g']=float('inf')
    a=model().fit_bellman(eps,'2019-01-01')
    assert not a['valid'] and len(a['selected_ids'])==120 and eps[-1]['episode_id'] in a['selected_ids']
    assert eps[0]['episode_id'] not in a['selected_ids']


def test_closed_end_sort_entry_tie_and_future_corruption_cannot_rewrite_policy():
    import copy
    eps=episodes(121)
    for e in eps:e['label_end']=pd.Timestamp('2018-12-01')
    expected=[e['episode_id'] for e in eps[1:]]
    a=model().fit_bellman(list(reversed(eps)),'2019-01-01');assert a['selected_ids']==expected
    future=copy.deepcopy(eps[0]);future['label_end']=pd.Timestamp('2019-01-01');future['prices']=[float('nan')];future['transitions'][0]['g']=1000.
    z=model().fit_bellman(eps+[future],'2019-01-01 12:00')
    np.testing.assert_array_equal(a['Q'],z['Q']);assert z['selected_ids']==expected


def test_age_only_ablation_collapses_bins_without_changing_reward_or_min_support():
    from c105_independent_models import stopping_policy
    eps=episodes();a=model().fit_bellman(eps,'2019-01-01',ablation=True);o=stopping_policy(eps,'2019-01-01',ablation=True)
    np.testing.assert_allclose(a['Q'],o['Q'],rtol=0,atol=1e-14)
    for b in range(4):assert a['n'][0,b]==60 and a['Q'][0,b]==pytest.approx(.03)


def bars(closes,when='2020-01-03 11:00',volume=1.):
    c=np.asarray(closes,float)
    return pd.DataFrame(dict(vremya=pd.date_range(when,periods=len(c),freq='10min'),open=c.copy(),high=c.copy(),low=c.copy(),close=c,volume=np.broadcast_to(volume,c.shape).astype(float)))


def known_context(raw):
    C=importlib.import_module('c105_context');ctx=C.prepare(raw)
    for key,value in dict(P=10.,S1=9.,S2=8.,R1=11.,R2=12.,A=2.,Q0=20.,Cprev=10.,ready=True).items():ctx['levels'][key]=value
    return ctx


def test_paper_cap_is_terminal_open_not_a_close_node_at_same_instant():
    P=importlib.import_module('c105_paper');b=bars([10,12,100,999,110],volume=[1,1,0,1,0])
    b.vremya=pd.to_datetime(['2020-01-03 11:00','2020-01-03 11:10','2020-01-03 11:20','2020-01-13 09:50','2020-01-13 10:00'])
    eps=P.episodes(b,'T',context=known_context(b));assert len(eps)==1;e=eps[0]
    assert e['label_end']==pd.Timestamp('2020-01-13 10:00') and e['cap']==e['label_end']
    assert [n['k'] for n in e['nodes']]==[0] #09:50close is10:00, not strictly before cap-fill
    assert len(e['transitions'])==1 and e['transitions'][0]['terminal']
    assert e['transitions'][0]['g']==pytest.approx(np.log(110/100))


def paper_pair(raw,signal=1):
    P=importlib.import_module('c105_paper');O=importlib.import_module('c105_independent_paper');ctx=known_context(raw)
    a=P.episode_from_signal(ctx,'T',signal);o=O.from_signal(ctx,'T',signal)
    assert a['entry_time']==o['entry_time'] and a['label_end']==o['label_end'] and a['cap']==o['cap']
    assert a['nodes']==o['nodes'] and a['transitions']==o['transitions'] and a['prices']==o['prices']
    return a


def test_paper_known_open_rewards_and_close_only_terminal_not_stop_price():
    b=bars([10,12,12,8,90,900]);b.open=[10,12,100,110,80,900]
    e=paper_pair(b)
    assert e['prices']==[100,110,80] and e['label_end']==b.vremya.iloc[4]
    assert [t['terminal'] for t in e['transitions']]==[False,True]
    assert [t['g'] for t in e['transitions']]==pytest.approx([np.log(1.1),np.log(80/110)])
    assert e['transitions'][-1]['next_b'] is None
    b.loc[5,['open','high','low','close']]=1
    assert paper_pair(b)['transitions']==e['transitions'] # no recovery after closed stop


def test_paper_twelve_nodes_no_fictional_thirteenth_or_future_endpoint():
    b=bars([10,12]+[12]*15);b.open=np.arange(len(b))+100.
    e=paper_pair(b)
    assert len(e['transitions'])==12 and [x['k'] for x in e['nodes']]==list(range(13))
    assert e['label_end']==b.vremya.iloc[14] and e['prices'][-1]==114
    assert e['transitions'][-1]['terminal'] and e['transitions'][-1]['next_b'] is None
    b.loc[15:,['open','high','low','close']]=1e8
    assert paper_pair(b)['transitions']==e['transitions']


def test_paper_zero_volume_does_not_create_node_or_stop_and_right_edge_is_unfinished():
    b=bars([10,12,1,1,12],volume=[1,1,0,0,1]);b.open=[10,12,100,200,300]
    e=paper_pair(b)
    assert e['label_end'] is None and not e['transitions'] and len(e['nodes'])==1
    assert not model().fit_bellman([e]*60,'2021-01-01')['valid']


def test_paper_cap_missing_entire_nominal_day_uses_first_observed_open():
    b=bars([10,12,100,110],volume=[1,1,0,0])
    b.vremya=pd.to_datetime(['2020-01-03 11:00','2020-01-03 11:10','2020-01-03 11:20','2020-01-14 12:00'])
    e=paper_pair(b)
    assert e['cap']==pd.Timestamp('2020-01-13 10:00') and e['label_end']==b.vremya.iloc[3]
    assert e['prices']==[100,110] and len(e['nodes'])==1


def test_paper_standard_previous_ignores_premarket_and_first_cross_not_entry_window():
    P=importlib.import_module('c105_paper');O=importlib.import_module('c105_independent_paper')
    b=bars([10,12,10,12,12],when='2014-12-01 09:50');ctx=known_context(b)
    # 10:00 has no previous STANDARD bar. 10:20 is the first actual cross, before live window.
    a=P.episodes(b,'T',ctx);o=O.episodes(b,'T',ctx)
    assert len(a)==len(o)==1 and a[0]['signal_bar']==3 and a[0]['entry_time'].year==2014
    assert a[0]['entry_time']==o[0]['entry_time']


def test_paper_no_next_same_day_fill_and_frozen_barriers_across_dates():
    P=importlib.import_module('c105_paper')
    b=bars([10,12,12]);b.vremya=pd.to_datetime(['2020-01-03 17:40','2020-01-03 17:50','2020-01-06 10:00'])
    assert P.episodes(b,'T',known_context(b))==[]
    b=bars([10,12,12,8,80]);b.vremya=pd.to_datetime(['2020-01-03 11:00','2020-01-03 11:10','2020-01-03 11:20','2020-01-06 10:00','2020-01-06 10:10'])
    ctx=known_context(b);ctx['levels'].loc[3:,'S1']=-100;ctx['levels'].loc[3:,'A']=np.nan
    e=P.episode_from_signal(ctx,'T',1)
    assert e['S1']==9 and e['A']==2 and e['label_end']==b.vremya.iloc[4]


def basket(count=10,volume=1.):
    return {f'T{i:02}':known_context(bars([10,11,12,13,14,15,16],when='2020-01-03 10:00',volume=volume)) for i in range(count)}


def test_peers_all_fresh_ready_not_arbitrary_eight_and_asof_inclusive():
    P=importlib.import_module('c105_peers');C=importlib.import_module('c105_context')
    contexts=basket(17);when=pd.Timestamp('2020-01-03 11:00');j,rows=P.select(contexts,'T00',when)
    assert len(j)==16 and len(rows)==16 and {r['quote_bar'] for r in rows}=={5}
    assert C.fresh(contexts['T00'],'2020-01-03 11:30')==6 # exact20min age
    assert C.fresh(contexts['T00'],'2020-01-03 11:30:01') is None
    assert C.fresh(contexts['T00'],'2020-01-04 10:00') is None
    contexts['T16']['levels']['ready']=False
    assert len(P.select(contexts,'T00',when)[0])==15


def test_peers_minimum_eight_future_quote_corruption_and_no_replacement():
    P=importlib.import_module('c105_peers');contexts=basket(9);when=pd.Timestamp('2020-01-03 11:00')
    chosen,_=P.select(contexts,'T00',when);assert len(chosen)==8
    before=P.statistic(contexts,chosen,when)[0]
    contexts['T08']['bars'].loc[6,'close']=1e10
    assert P.statistic(contexts,chosen,when)[0]==before
    contexts['T08']=known_context(bars([10,11,12,13,14,15,16],when='2020-01-03 10:00',volume=0.))
    assert P.select(contexts,'T00',when)[0] is None
    assert np.isnan(P.statistic(contexts,chosen,when)[0])


def test_fixed_eleven_baseline_never_backfills_and_own_prefix_oracle():
    C=importlib.import_module('c105_context');O=importlib.import_module('c105_independent_context')
    ctx=known_context(bars([10,11,12,13,14,15,999],when='2020-01-03 10:00'))
    assert C.baseline(ctx,'2020-01-03')==O.baseline(ctx,'2020-01-03')==dict(W0=12.5,A=2.,Q0=20.)
    ctx=known_context(bars([10,11,12,13,14,15,999],when='2020-01-03 10:00',volume=[1,1,1,1,1,0,1]))
    assert C.baseline(ctx,'2020-01-03') is O.baseline(ctx,'2020-01-03') is None


def compare_events(contexts,name,parameter):
    E=importlib.import_module('c105_events');O=importlib.import_module('c105_independent_signals')
    raws={k:v['bars'] for k,v in contexts.items()}
    a=E.generate_basket(raws,name,parameter,contexts);o=O.generate(contexts,name,parameter)
    keys=['signal_bar','signal_time','eligible','cap_kind']
    for ticker in contexts:
        assert a[ticker]['events'].reindex(columns=keys).to_dict('records')==o[ticker]['events'].reindex(columns=keys).to_dict('records')
        assert a[ticker]['states'].potential.tolist()==o[ticker]['states'].potential.tolist()
    return a


def test_positive_relative_pivot_first_initialization_not_entry():
    contexts={f'T{i}':known_context(bars([10,10,10],when='2020-01-03 11:00')) for i in range(9)}
    contexts['T0']=known_context(bars([10,9,10],when='2020-01-03 11:00'))
    generated=compare_events(contexts,'S5-1',.5)['T0']
    assert generated['events'].signal_bar.tolist()==[1] and generated['events'].eligible.all()
    assert generated['events'].iloc[0].lower==8 and len(generated['events'].iloc[0].group)==8


def test_positive_hmm_minimum_transitions_first_event_and_guard_burn():
    ctx=known_context(bars(np.arange(20)+100.,when='2020-01-03 10:00'))
    ctx['levels']['P']=90.;ctx['levels']['R1']=200.
    a=compare_events({'T':ctx},'S5-2',.9)['T']
    assert a['events'].signal_bar.tolist()==[9] and a['states'].iloc[9]['n']==8
    ctx['levels']['R1']=1.
    a=compare_events({'T':ctx},'S5-2',.9)['T']
    assert a['events'].signal_bar.tolist()==[9] and not a['events'].iloc[0].eligible


def test_positive_bellman_separate_closed_training_before_actual_cross():
    pieces=[]
    for day in pd.bdate_range('2018-01-01',periods=63):
        b=bars([10,11.1,8,10],when=day+pd.Timedelta(hours=11));b.open=[10,11.1,100,110];pieces.append(b)
    ctx=known_context(pd.concat(pieces,ignore_index=True))
    a=compare_events({'T':ctx},'S5-3',120)['T']
    assert len(a['events'])==63 and not a['events'].iloc[59].eligible and a['events'].iloc[60].eligible
    fit=a['events'].iloc[60].fit
    assert fit['Q'][0,1]==pytest.approx(np.log(1.1)) and len(fit['selected_ids'])==60
    assert max(fit['label_ends'])<a['events'].iloc[60].signal_time.normalize()


def test_positive_three_hour_loo_needs_four_hours_and_historical_positions():
    ctx=known_context(bars(np.repeat([10,20,30,40],6),when='2020-01-03 10:00'))
    a=compare_events({'T':ctx},'S6-1',.1)['T']
    assert a['events'].signal_bar.tolist()==[23] and a['events'].iloc[0].eligible
    state=a['states'].iloc[23]
    assert state.J==5 and state.W==30 and state.F==[35.,30.,25.]
    assert a['events'].iloc[0].lower==24.5


def test_positive_volume_time_spread_arm_then_later_cross_never_same_bar():
    ctx=known_context(bars([10]*6+[10,8,8,8],when='2020-01-03 10:00'))
    # Exact reducer fixture separates event automaton from prefix arithmetic.
    ctx['prefix']['W']=[10]*7+[10.4,10.5,10.5];ctx['prefix']['T']=[10]*10
    a=compare_events({'T':ctx},'S6-2',.1)['T']
    assert a['events'].signal_bar.tolist()==[7] and a['events'].iloc[0].eligible
    assert a['states'].iloc[6].D==0 and a['events'].iloc[0].lower==6


def test_positive_peer_vwap_debt_fixed_eleven_and_all_fresh_cohort():
    contexts={f'T{i}':known_context(bars([10]*6+[16,16,16],when='2020-01-03 10:00')) for i in range(9)}
    contexts['T0']=known_context(bars([10]*7+[11,11],when='2020-01-03 10:00'))
    a=compare_events(contexts,'S6-3',.5)['T0']
    assert a['events'].signal_bar.tolist()==[7] and a['events'].iloc[0].eligible
    assert a['states'].iloc[7].B==.75 and a['states'].iloc[7].di==.0625
    assert a['states'].iloc[7].gi==.5 and a['events'].iloc[0].base['W0']==10


def handcrafted(ctx,name='S5-2',signal=0,**changes):
    row=ctx['bars'].iloc[signal]
    event=dict(signal_bar=signal,signal_time=row.decision_time,name=name,parameter=.9,eligible=True,
               lower=0.,target=1000.,cap_kind='daily',cap=row.den+pd.Timedelta(hours=18),ablation=False)
    event.update(changes)
    states=pd.DataFrame(dict(pi=np.ones(len(ctx['bars'])),J=np.ones(len(ctx['bars']))))
    return dict(events=pd.DataFrame([event]),states=states)


def compare_execution(contexts,generated):
    X=importlib.import_module('c105_execution');O=importlib.import_module('c105_independent_execution')
    raws={k:v['bars'] for k,v in contexts.items()};a=X.simulate_basket(raws,generated,contexts=contexts);o=O.simulate(contexts,generated)
    for ticker in contexts:
        np.testing.assert_array_equal(a[ticker]['position'],o[ticker]['position'])
        keys=['bar','timestamp','old_x','x','delta_x','fee','reason','signal_bar','cap']
        assert a[ticker]['ledger'].reindex(columns=keys).to_dict('records')==o[ticker]['ledger'].reindex(columns=keys).to_dict('records')
    return a


def test_joint_fill_is_next_own_open_partial_basket_no_future_package_requirement():
    contexts={'A':known_context(bars([100,100,100],when='2020-01-03 11:00')),
              'B':known_context(bars([100,100,100],when='2020-01-03 11:00'))}
    contexts['B']['bars'].loc[1:,'vremya']=pd.to_datetime(['2020-01-03 11:40','2020-01-03 11:50'])
    contexts['B']['bars']['decision_time']=contexts['B']['bars'].vremya+pd.Timedelta(minutes=10)
    generated={t:handcrafted(c) for t,c in contexts.items()};a=compare_execution(contexts,generated)
    assert a['A']['ledger'].timestamp.iloc[0]==pd.Timestamp('2020-01-03 11:10')
    assert a['B']['ledger'].timestamp.iloc[0]==pd.Timestamp('2020-01-03 11:40')
    # Each filled paper consumes 1/17; an absent/future peer fill never redistributes its budget.
    assert a['A']['position'][1]/17==1/17 and a['B']['position'][0]==0
    b=compare_execution(dict(reversed(list(contexts.items()))),dict(reversed(list(generated.items()))))
    np.testing.assert_array_equal(a['A']['position'],b['A']['position'])


@pytest.mark.parametrize('when,forbid',[('2014-12-01 11:00',False),('2020-01-03 10:50',False),('2020-01-03 11:00',True)])
def test_no_actual_warmup_prewindow_or_dividend_fill(when,forbid):
    ctx=known_context(bars([100]*3,when=when));ctx['bars']['zapret_div']=forbid
    result=compare_execution({'T':ctx},{'T':handcrafted(ctx)})['T']
    assert not result['position'].any() and result['ledger'].empty


def test_gap_entry_executes_actual_open_then_close_stop_next_open_with_two_fees():
    ctx=known_context(bars([100,8,90,90]));ctx['bars']['open']=[100,5,50,90]
    generated={'T':handcrafted(ctx,lower=9.)};a=compare_execution({'T':ctx},generated)['T']
    np.testing.assert_array_equal(a['position'],[0,1,0,0])
    assert a['ledger'].bar.tolist()==[1,2] and a['ledger'].fee.sum()==.001
    assert a['ledger'].reason.tolist()==['entry','lower']


def test_cap_priority_zero_volume_missing_exact_hour_and_entire_day():
    ctx=known_context(bars([100]*5,volume=[1,1,0,0,0]))
    ctx['bars']['vremya']=pd.to_datetime(['2020-01-03 11:00','2020-01-03 11:10','2020-01-03 17:50','2020-01-06 10:20','2020-01-06 10:30'])
    ctx['bars']['decision_time']=ctx['bars'].vremya+pd.Timedelta(minutes=10)
    a=compare_execution({'T':ctx},{'T':handcrafted(ctx)})['T']
    assert a['ledger'].reason.tolist()==['entry','cap'] and a['ledger'].bar.tolist()==[1,3]


def test_active_bellman_fit_and_barriers_frozen_despite_new_nofit_and_nan_levels():
    ctx=known_context(bars([12]*6));fit=dict(valid=True,n=np.full((12,4),60),Q=np.full((12,4),.01),fit_time=pd.Timestamp('2019-01-01'))
    generated={'T':handcrafted(ctx,'S5-3',cap_kind='six',fit=fit,R1=11.,A=2.)}
    ctx['levels'].loc[2:,['A','Q0']]=np.nan;ctx['levels'].loc[2:,'ready']=False
    generated['T']['states']['fit_valid']=False
    a=compare_execution({'T':ctx},generated)['T']
    np.testing.assert_array_equal(a['position'],[0,1,1,1,1,1])
    assert a['stops'].fit_time.eq(pd.Timestamp('2019-01-01')).all()
    assert a['campaigns'].iloc[0].fit['Q'][1,0]==.01


def rate_fixture():
    return pd.Series([.055,.07,.075,.08,.095,.105,.17,.17,.11],index=pd.to_datetime([
        '2014-01-01','2014-03-03','2014-04-25','2014-07-25','2014-11-05','2014-12-11','2014-12-16','2015-01-01','2015-12-30']),dtype='float64')


def test_nominal_rate_seven_calendar_dates_effective_boundaries_and_own_overlay():
    R=importlib.import_module('c105_rates');O=importlib.import_module('c105_independent_rates')
    base=rate_fixture();before=base.copy(deep=True);a=R.adjust_nominal(base);o=O.apply(base)
    pd.testing.assert_series_equal(a,o,check_flags=False)
    days=pd.date_range('2014-01-01','2015-12-30');old=R.asof_values(base,days);new=R.asof_values(a,days)
    changed=days[old!=new]
    assert changed.tolist()==pd.to_datetime(['2014-04-25','2014-04-26','2014-04-27','2014-07-25','2014-07-26','2014-07-27','2014-12-11']).tolist()
    assert R.asof_values(a,pd.to_datetime(['2014-04-28','2014-07-28','2014-12-12'])).tolist()==[.075,.08,.105]
    pd.testing.assert_series_equal(base,before);np.testing.assert_array_equal(base.loc['2015':].to_numpy().view('u8'),a.loc['2015':].to_numpy().view('u8'))
    assert a.attrs['nominal_units']=='annual_fraction' and a.attrs['c105_rate_view']==R.VIEW


@pytest.mark.parametrize('bad',['units','version','double','original','effective','percent'])
def test_nominal_rate_unknown_units_versions_double_application_failclosed(bad):
    R=importlib.import_module('c105_rates');base=rate_fixture();kwargs={}
    if bad=='units':kwargs['units']='percent'
    if bad=='version':kwargs['source_version']='unknown'
    if bad=='double':base=R.adjust_nominal(base)
    if bad=='original':base.loc[pd.Timestamp('2014-04-25')]=.123
    if bad=='effective':base.loc[pd.Timestamp('2014-04-28')]=.123;base=base.sort_index()
    if bad=='percent':base*=100
    with pytest.raises(ValueError):R.adjust_nominal(base,**kwargs)


def test_nominal_rate_daily_source_preserves_all_other_values_and_original_reference():
    R=importlib.import_module('c105_rates');base=rate_fixture()
    calendar=pd.date_range('2014-01-01','2015-12-30');daily=pd.Series(R.asof_values(base,calendar),index=calendar)
    original=daily.copy(deep=True);corrected=R.adjust_nominal(daily)
    corrected.loc[pd.Timestamp('2015-01-01')]=999
    assert original.loc['2015-01-01']==daily.loc['2015-01-01']==.17
    assert not np.shares_memory(daily.values,corrected.values)
    proof=R.proof();assert proof['units']=='annual_fraction' and proof['view_id']==R.VIEW
    assert proof['audit_csv_sha256']=='188004d51c7e42a9e54adf57a92b72cee25620f03327cab964180e079bcd449b'


@pytest.mark.parametrize('name,parameter',[('S5-1',.5),('S5-2',.9),('S6-1',.1),('S6-2',.1),('S6-3',.5)])
def test_future_price_and_volume_corruption_preserves_old_closed_states(name,parameter):
    import copy
    E=importlib.import_module('c105_events');contexts=basket(9)
    raws={k:v['bars'] for k,v in contexts.items()};a=E.generate_basket(raws,name,parameter,contexts)
    changed=copy.deepcopy(contexts)
    for ctx in changed.values():
        ctx['bars'].loc[6,['open','high','low','close']]=1e8
        ctx['bars'].loc[6,'volume']=1e10
        ctx['bars'].loc[6,'vplus']=1e10
        ctx['prefix'].loc[6,['W','T']]=1e9
    z=E.generate_basket({k:v['bars'] for k,v in changed.items()},name,parameter,changed)
    for ticker in contexts:
        pd.testing.assert_frame_equal(a[ticker]['states'].iloc[:6],z[ticker]['states'].iloc[:6])


@pytest.mark.parametrize('mutant',['hmm','nextopen','fee','stalepeer','zeroQ'])
def test_real_injected_mutants_are_detected_by_independent_oracles(monkeypatch,mutant):
    if mutant=='hmm':
        M=model();original=M.hmm_step
        monkeypatch.setattr(M,'hmm_step',lambda *a,**k:dict(original(*a,**k),pi=1.))
        with pytest.raises(AssertionError):test_forward_hmm_known_answers_ties_zero_volume_and_no_input_mutation()
    elif mutant in ('nextopen','fee'):
        X=importlib.import_module('c105_execution');original=X.change
        def altered(state,row,i,x,reason,signal):
            original(state,row,i,x,reason,signal)
            state['ledger'][-1]['bar']=signal if mutant=='nextopen' else state['ledger'][-1]['bar']
            if mutant=='fee':state['ledger'][-1]['fee']=0.
        monkeypatch.setattr(X,'change',altered)
        with pytest.raises(AssertionError):test_gap_entry_executes_actual_open_then_close_stop_next_open_with_two_fees()
    elif mutant=='stalepeer':
        P=importlib.import_module('c105_peers');monkeypatch.setattr(P,'fresh',lambda context,time:0)
        with pytest.raises(AssertionError):test_peers_minimum_eight_future_quote_corruption_and_no_replacement()
    else:
        M=model();original=M.fit_bellman
        def altered(*a,**k):
            value=original(*a,**k);value['Q'][0,0]=np.nan;return value
        monkeypatch.setattr(M,'fit_bellman',altered)
        with pytest.raises(AssertionError):test_bellman_known_backward_values_zero_cells_and_independent_recursion()


def test_end_to_end_nominal_market_book_persisted_rate_isolation(tmp_path,monkeypatch):
    from c105_independent_synthetic import rate_book_evidence
    R=importlib.import_module('c105_rates');base=rate_fixture();items,sources=rate_book_evidence(tmp_path,monkeypatch,base)
    corrections=pd.to_datetime(['2014-04-25','2014-04-26','2014-04-27','2014-07-25','2014-07-26','2014-07-27','2014-12-11'])
    for name,market,frame,metadata in items:
        series=pd.Series(frame.rate.to_numpy(),index=pd.DatetimeIndex(frame.date))
        expected=base if name.startswith('original') else R.adjust_nominal(base)
        np.testing.assert_array_equal(series.loc[corrections],R.asof_values(expected,corrections))
        np.testing.assert_array_equal(series.loc['2015':].to_numpy().view('u8'),R.asof_values(base,series.loc['2015':].index).view('u8'))
        assert metadata['rate_view_id']==(R.BASE_VERSION if name.startswith('original') else R.VIEW)
    items[0][1]['stavka'].iloc[0]=999
    assert items[-1][1]['stavka'].iloc[0]==.055 and items[1][1]['stavka'].iloc[0]==.055
    # Counterfactual prices/rewards have no rate argument; replacing nominal evidence cannot alter them.
    b=bars([10,12,12,8,90]);before=paper_pair(b)['transitions'];sources['rate_adjusted_nominal']*=999
    assert paper_pair(b)['transitions']==before


def test_production_public_saved_only_full8_attempts14moneyviews(tmp_path,monkeypatch):
    from c105_independent_fixture import production
    R=importlib.import_module('c105_reproduce');path=production(tmp_path,monkeypatch,rate_fixture())
    def forbidden(*a,**k):raise AssertionError('strategy/loader during saved verify')
    for module,function in [('c105_inputs','load_markets'),('c105_events','generate_basket'),('c105_models','fit_bellman')]:monkeypatch.setattr(importlib.import_module(module),function,forbidden)
    result=R.verify_artifacts(path)
    assert result['attempts']==8 and result['saved_money_views']==14 and result['historical_reruns']==0


@pytest.mark.parametrize('name,view',[(f'{s}-{n}','primary') for s in ('S5','S6') for n in (1,2,3)]+[(f'control_{s}',v) for s in ('S5','S6') for v in ('original_unmasked_standard','original_cut_standard','normalized_cut_standard','normalized_cut_fullraw')])
@pytest.mark.parametrize('kind',['empty','partial'])
def test_production_public_empty_partial_never_skip_any14_view(tmp_path,monkeypatch,name,view,kind):
    from c105_independent_fixture import production
    path=production(tmp_path,monkeypatch,rate_fixture(),(name,view,kind))
    with pytest.raises(ValueError):importlib.import_module('c105_reproduce').verify_artifacts(path)


@pytest.mark.parametrize('kind',['states','bar','rate','trace'])
def test_production_sealed_hashes_do_not_hide_missing_semantic_evidence(tmp_path,monkeypatch,kind):
    from c105_independent_fixture import production
    path=production(tmp_path,monkeypatch,rate_fixture(),('S5-1','primary',kind))
    with pytest.raises(ValueError):importlib.import_module('c105_reproduce').verify_artifacts(path)


@pytest.mark.parametrize('case',['context','hour_zero_gap','prefix_zero','node12','durability','own_guards','active_cohort','own_centre_artifacts','mutation_matrix','separate_models'])
def test_additional_independent_edge_oracles(tmp_path,monkeypatch,case):
    getattr(importlib.import_module('c105_independent_edges'),'check_'+case)(tmp_path,monkeypatch)
