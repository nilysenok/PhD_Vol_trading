"""C104 synthetic oracles: no historical reads or author-test edits."""
import importlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from c104_independent_synthetic import bars, context, synthetic_view, monetary_payload, production_fixture






CASES=[('S5-1',[9.,8.,10.,8.5,10.,9.,11.,11.],6,2.),
       ('S5-2',[10.,11.,13.,10.,13.,14.,11.,11.],5,4.),
       ('S5-3',[9.,11.,11.,10.,9.,10.,11.,9.,9.],1,2.),
       ('S6-1',[10.,12.,10.,8.,9.,10.5,10.5],5,2.),
       ('S6-2',[10.,9.,10.,9.,10.,11.,9.,9.],5,2.),
       ('S6-3',[10.,8.,10.,12.,10.,7.,9.,13.,13.],7,2.)]


@pytest.mark.parametrize('name,closes,index,A',CASES)
def test_six_known_structural_events(name,closes,index,A):
    spec=importlib.import_module('c104_spec');b=bars(closes)
    generated=spec.generate(b,name,context=context(b,A=A))
    ev=generated['events']
    assert list(ev.signal_bar)==[index],name
    assert bool(ev.eligible.iloc[0])
    assert ev.signal_time.iloc[0]==b.vremya.iloc[index]+pd.Timedelta(minutes=10)


def test_extremum_confirmation_is_right_close_not_center_or_future():
    P=importlib.import_module('c104_patterns');b=bars([10,8,10,9,11])
    x=P.confirmed_extrema(b,1)
    low=x[x.kind=='low'].iloc[0]
    assert low.center_bar==1 and low.confirmation_bar==2
    assert low.confirmation_time==b.vremya.iloc[2]+pd.Timedelta(minutes=10)
    assert P.confirmed_extrema(b.iloc[:2],1).empty
    changed=b.copy();changed.loc[3:,'close']=-100.
    pd.testing.assert_frame_equal(x[x.confirmation_bar<=2].reset_index(drop=True),
        P.confirmed_extrema(changed,1).query('confirmation_bar<=2').reset_index(drop=True))


@pytest.mark.parametrize('bad',['tie','zero','missing','date'])
def test_extremum_window_is_not_compressed_across_bad_bar(bad):
    P=importlib.import_module('c104_patterns');b=bars([10,8,10])
    if bad=='tie':b.loc[0,'close']=8
    if bad=='zero':b.loc[0,'volume']=0
    if bad=='missing':b.loc[2,'vremya']+=pd.Timedelta(minutes=10)
    if bad=='date':b.vremya=pd.to_datetime(['2020-01-02 23:40','2020-01-02 23:50','2020-01-03 00:00'])
    assert P.confirmed_extrema(b,1).empty


def test_compression_never_changes_confirmed_stream_or_more_shallow_low():
    P=importlib.import_module('c104_patterns');sequence=[]
    first={'kind':'low','value':8.,'center_bar':1};higher={'kind':'low','value':9.,'center_bar':3}
    assert P.compressed_update(sequence,first)=='append'
    assert P.compressed_update(sequence,higher)=='ignore' and sequence==[first]
    assert P.compressed_update(sequence,dict(first,center_bar=5))=='ignore'
    assert P.compressed_update(sequence,dict(first,value=7.,center_bar=7))=='replace'
    assert first['value']==8. and sequence[0]['center_bar']==7


def test_pnf_large_gap_makes_one_reversal_without_phantom_columns():
    P=importlib.import_module('c104_patterns');s={}
    for n in [0,1,3]:s,down=P.pnf_update(s,n,3)
    s,down=P.pnf_update(s,-100,3)
    assert down and s['direction']=='O' and s['last_X']==3 and s['minbox']==-100
    s,down=P.pnf_update(s,100,3)
    assert not down and s['direction']=='X' and s['maxbox']==100 and s['last_X']==3


def hand_event(signal=0,mode='barrier',**extra):
    return dict(signal_bar=signal,eligible=True,mode=mode,target=12.,lower=8.,parameter=2,**extra)


def execute(b,*events,**aux):
    return importlib.import_module('c104_execution').simulate(b,dict(events=pd.DataFrame(events),**aux))


def test_next_open_gap_both_highlow_barriers_and_entry_close_exit():
    b=bars([10.,11.,13.,13.]);b.loc[1,'open']=14.;b.loc[1,'high']=20.;b.loc[1,'low']=1.
    result=execute(b,hand_event())
    np.testing.assert_array_equal(result['position'],[0.,1.,1.,0.])
    assert list(result['ledger'].bar)==[1,3] and result['ledger'].fee.sum()==pytest.approx(.001)
    assert list(result['ledger'].signal_bar)==[0,2]


def test_cap_priority_and_vzero_pending_still_execute():
    b=bars([10,10,10,10],when='2020-01-02 17:30');b.volume=[1,0,1,0]
    result=execute(b,hand_event())
    np.testing.assert_array_equal(result['position'],[0.,1.,1.,0.])
    assert result['ledger'].iloc[-1].reason=='timer'
    b=bars([10,10],when='2020-01-02 17:50')
    assert execute(b,hand_event())['ledger'].empty


def test_swing_late_same_day_fill_and_weekday_cap_missing10_and_whole_day():
    b=bars([10,10,10,10],when='2020-01-03 17:50')
    b.vremya=pd.to_datetime(['2020-01-03 17:50','2020-01-03 23:00','2020-01-13 09:50','2020-01-13 10:20']);b.volume=[1,0,1,0]
    result=execute(b,hand_event(mode='swing'))
    np.testing.assert_array_equal(result['position'],[0,1,1,0])
    assert result['ledger'].iloc[0]['cap']==pd.Timestamp('2020-01-13 10:00')
    assert result['ledger'].iloc[-1].reason=='timer'
    b.loc[len(b)-1,'vremya']=pd.Timestamp('2020-01-14 08:00')
    assert execute(b,hand_event(mode='swing'))['position'][-1]==0
    b.loc[1,'vremya']=pd.Timestamp('2020-01-04 10:00')
    assert not execute(b,hand_event(mode='swing'))['position'].any()


def test_dividend_ban_actual_fill_warmup_and_first_event_quota():
    b=bars([10]*6);b['zapret_div']=[False,True,False,False,False,False]
    assert not execute(b,hand_event(),hand_event(signal=3))['position'].any()
    b=bars([10]*6,when='2020-01-02 10:40')
    assert not execute(b,hand_event(),hand_event(signal=3))['position'].any()
    b=bars([10]*2,when='2014-12-18 11:00')
    assert not execute(b,hand_event(mode='swing'))['position'].any()


def test_swing_uses_every_raw_low_and_ignores_center_before_entry():
    b=bars([9,11,11,11,11,11,11,11,9,9]);P=importlib.import_module('c104_patterns')
    lows=pd.DataFrame([dict(kind='low',center_bar=0,confirmation_bar=2,value=10.5),
                       dict(kind='low',center_bar=2,confirmation_bar=4,value=8.5),
                       dict(kind='low',center_bar=5,confirmation_bar=7,value=9.5)])
    result=execute(b,hand_event(signal=0,mode='swing'),extrema=lows)
    stops=result['stops'].set_index('bar')
    assert stops.loc[2,'next_Z']==8. and stops.loc[2,'accepted_centers']==[]
    assert stops.loc[4,'next_Z']==8.5 and stops.loc[7,'next_Z']==9.5
    assert stops.loc[8,'old_Z']==9.5 and bool(stops.loc[8,'hit'])
    np.testing.assert_array_equal(result['position'],[0,1,1,1,1,1,1,1,1,0])




def test_artifact_verifier_detects_whole_attempt_pruned_from_lifecycle(tmp_path):
    import json
    A=importlib.import_module('c104_artifacts');out=tmp_path/'run';store=A.RunStore(out,{'synthetic':True})
    store.evaluate('S5-1','S5',synthetic_view);store.finish({'S5-1':{'status':'done'}})
    assert A.verify(out)['attempts']==1
    events=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
    (out/'lifecycle.jsonl').write_text('\n'.join(json.dumps(x) for x in events if x['status'] not in ['START','SUCCESS'])+'\n')
    with pytest.raises(ValueError):A.verify(out)


def test_dual_anchor_freezes_original_pair_even_after_deeper_confirmed_low():
    S=importlib.import_module('c104_spec');b=bars([10,12,10,8,9,7,9,10.5,10.5])
    g=S.generate(b,'S6-1',context=context(b));e=g['events'].iloc[0]
    assert e.signal_bar==7 and e.anchor_high==1 and e.anchor_low==3 and e.confirmation_bar==4
    assert e.lower==8 and e.target==12
    assert len(g['patterns'].query("action=='freeze_anchors'"))==1


def test_divergence_uses_historical_vwap_at_lows_not_current_prefix():
    S=importlib.import_module('c104_spec');b=bars([10,8,10,12,10,7,9,13,13])
    e=S.generate(b,'S6-3',context=context(b))['events'].iloc[0]
    assert list(e.centers)==[1,3,5] and e.confirmation_bar==6
    assert e.W_low1==9. and e.W_low2==9.5 and e.signal_bar==7


@pytest.mark.parametrize('which',['sixth','seventh','zero_at_lower'])
def test_divergence_six_observed_bars_zero_volume_clock_and_no_rearm(which):
    S=importlib.import_module('c104_spec');b=bars([10,8,10,12,10,7,9,9,9,9,9,9,13,13])
    if which=='seventh':b.loc[12,'close']=9
    if which=='zero_at_lower':b.loc[7,['close','volume']]=[7.,0.]
    g=S.generate(b,'S6-3',context=context(b))
    assert list(g['events'].signal_bar)==([] if which=='seventh' else [12])
    if which=='seventh':assert len(g['patterns'].query("action=='timeout_six'"))==1


def test_tick_rule_ties_vzero_and_overshoot_do_not_create_phantom_blocks():
    F=importlib.import_module('c104_events_s6');P=importlib.import_module('c104_patterns')
    b=bars([10,9,100,9,10,10],volume=[1,1,0,1,1,1]);bb=P.prepare(b)['bars']
    rows=F.volume_blocks(bb,np.arange(len(b)),2.)
    assert [(r['bar'],r['I']) for r in rows]==[(1,-.5),(4,0.)]
    assert [r['sigma_last'] for r in rows]==[-1,1]
    b=bars([10,9,10,11],volume=[5,1,1,1]);bb=P.prepare(b)['bars']
    rows=F.volume_blocks(bb,np.arange(len(b)),2.)
    assert [(r['first_bar'],r['bar'],r['volume']) for r in rows]==[(0,0,5.),(1,2,2.)]


def test_first_pnf_up_column_never_signals_and_vzero_does_not_update_it():
    S=importlib.import_module('c104_spec');b=bars([10,11,100,13],volume=[1,1,0,1])
    g=S.generate(b,'S5-2',context=context(b,A=4.))
    assert g['events'].empty and list(g['pnf'].bar)==[0,1,3]
    assert g['pnf'].last_X.isna().all()


@pytest.mark.parametrize('name,closes,index,A',CASES)
def test_future_prices_volumes_never_change_past_events_or_positions(name,closes,index,A):
    S=importlib.import_module('c104_spec');E=importlib.import_module('c104_execution');b=bars(closes)
    cut=len(b)-1;changed=b.copy();changed.loc[cut:,['open','high','low','close']]*=5;changed.loc[cut:,'volume']*=7
    a=S.generate(b,name,context=context(b,A=A));z=S.generate(changed,name,context=context(changed,A=A))
    pd.testing.assert_frame_equal(a['events'][a['events'].signal_bar<cut].reset_index(drop=True),z['events'][z['events'].signal_bar<cut].reset_index(drop=True))
    np.testing.assert_array_equal(E.simulate(b,a)['position'][:cut],E.simulate(changed,z)['position'][:cut])


def test_mutated_future_extremum_availability_is_detected(monkeypatch):
    P=importlib.import_module('c104_patterns');original=P.confirmed_extrema
    def future(*args,**kwargs):
        x=original(*args,**kwargs);x['confirmation_bar']=x.center_bar;return x
    monkeypatch.setattr(P,'confirmed_extrema',future)
    with pytest.raises(AssertionError):test_extremum_confirmation_is_right_close_not_center_or_future()


def test_mutated_signal_bar_fill_is_detected(monkeypatch):
    E=importlib.import_module('c104_execution');original=E.simulate
    def samebar(*args,**kwargs):
        r=original(*args,**kwargs);r['position']=np.roll(r['position'],-1);return r
    monkeypatch.setattr(E,'simulate',samebar)
    with pytest.raises(AssertionError):test_next_open_gap_both_highlow_barriers_and_entry_close_exit()


def test_real_swing_higher_second_fractal_low_is_used_without_confirmed_high():
    S=importlib.import_module('c104_spec');b=bars([10,12,11,10,9,10,11,11,10.5,10,9.5,10,11,11,9.4,9.4])
    g=S.generate(b,'S5-3',context=context(b));lows=g['extrema'].query("kind=='low'")
    assert list(lows.center_bar)==[4,10] and list(lows.value)==[9.,9.5]
    result=importlib.import_module('c104_execution').simulate(b,g)
    assert result['stops'].set_index('bar').loc[12,'next_Z']==9.5
    assert result['position'][14]==1 and result['position'][15]==0


def test_real_fractal_center_before_entry_is_never_used_for_swing_stop():
    b=bars([11,10,9,10,11,8.5,8.5],when='2020-01-02 10:30')
    result=execute(b,hand_event(signal=3,mode='swing'))
    stop=result['stops'].set_index('bar').loc[4]
    assert list(stop.available_centers)==[2] and list(stop.accepted_centers)==[] and stop.next_Z==8.
    np.testing.assert_array_equal(result['position'],[0,0,0,0,1,1,1])


@pytest.mark.parametrize('error',[ValueError,KeyboardInterrupt])
def test_durable_start_and_failed_attempt_survive_with_partial_files(tmp_path,error):
    import json
    A=importlib.import_module('c104_artifacts');out=tmp_path/'run';store=A.RunStore(out,{'synthetic':True})
    def fail():
        logged=[json.loads(x) for x in (out/'lifecycle.jsonl').read_text().splitlines()]
        assert logged[-1]['status']=='START'
        raise error('known callback failure')
    with pytest.raises(error):store.evaluate('S5-1','S5',fail)
    logged=[json.loads(x) for x in (out/'lifecycle.jsonl').read_text().splitlines()]
    assert [r['status'] for r in logged]==['RUN_START','START','INTERRUPTED' if error is KeyboardInterrupt else 'ERROR']
    assert A.verify(out,require_complete=False)['status']=='INCOMPLETE'
    store.finish({'known_failure':True});assert A.verify(out)['failed_attempts']==1


def test_tables_persist_before_scorer_failure_and_previous_success_preserved(tmp_path):
    import hashlib
    A=importlib.import_module('c104_artifacts');out=tmp_path/'run';store=A.RunStore(out,{'synthetic':True})
    store.evaluate('S5-1','S5',synthetic_view)
    previous={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*.parquet')}
    def fail(result):
        assert len(list(out.rglob('*.parquet')))==10
        raise ValueError('scoring only failure')
    with pytest.raises(ValueError):store.evaluate('S5-2','S5',synthetic_view,scorer=fail)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in previous.items())
    store.finish({'partial_scoring':True});proof=A.verify(out)
    assert proof['attempts']==2 and proof['failed_attempts']==1 and proof['checked_tables']==5


@pytest.mark.parametrize('change',['duplicate','unlisted','table'])
def test_completed_inventory_rejects_duplicate_attempt_unlisted_file_and_table_edit(tmp_path,change):
    import json
    A=importlib.import_module('c104_artifacts');out=tmp_path/'run';store=A.RunStore(out,{'synthetic':True})
    store.evaluate('S5-1','S5',synthetic_view);store.finish({'done':True})
    if change=='duplicate':
        path=out/'lifecycle.jsonl';rows=path.read_text().splitlines();rows.insert(2,rows[1]);path.write_text('\n'.join(rows)+'\n')
    elif change=='unlisted':(out/'unlisted.txt').write_text('extra')
    else:next(out.rglob('dni.parquet')).write_bytes(b'changed')
    with pytest.raises(ValueError):A.verify(out)


def test_artifact_verify_reads_only_artifacts_and_preserves_every_byte(tmp_path,monkeypatch):
    import hashlib
    A=importlib.import_module('c104_artifacts');R=importlib.import_module('c104_reproduce');out=tmp_path/'run'
    store=A.RunStore(out,{'synthetic':True});store.evaluate('S5-1','S5',synthetic_view);store.finish({'done':True})
    before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}
    def forbidden(*a,**k):raise AssertionError('history/strategy call during verify')
    monkeypatch.setattr(importlib.import_module('c103_inputs'),'load_markets',forbidden)
    monkeypatch.setattr(importlib.import_module('c104_spec'),'generate',forbidden)
    assert A.verify(out)['historical_reruns']==0
    assert before=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file()}
    with pytest.raises(FileExistsError):A.RunStore(out,{'replace':True})


def test_exact_target_bytes_values_and_literal_lazy_dependency_closure(tmp_path):
    import copy,hashlib
    P=importlib.import_module('c104_provenance');A=importlib.import_module('c104_artifacts')
    csv=tmp_path/'goals.csv';raw=b'\xef\xbb\xbfstrategiya,pokazatel,znachenie\nS5,sharpe_ew,1.28\nS6,sharpe_ew,2.06\n';csv.write_bytes(raw)
    snap=P.target_snapshot(csv)
    assert snap['bytes_hex']==raw.hex() and snap['sha256']==hashlib.sha256(raw).hexdigest()
    assert snap['values']=={'S5':{'sharpe_ew':1.28},'S6':{'sharpe_ew':2.06}}
    csv.unlink();A.verify_target(snap)
    wrong=copy.deepcopy(snap);wrong['values']['S5']['sharpe_ew']=99
    with pytest.raises(ValueError):A.verify_target(wrong)
    first=tmp_path/'first.py';first.write_text("import second\ndef loader(): return _mod('third')\n")
    (tmp_path/'second.py').write_text('x=1\n');(tmp_path/'third.py').write_text('x=2\n')
    assert {p.name for p in P.source_closure([first],[tmp_path])}=={'first.py','second.py','third.py'}


def test_actual_financial_adapter_and_aux_journals_match_known_net(tmp_path,monkeypatch):
    import types
    folder=str(Path(__file__).resolve().parents[2]/'scripts/diap');sys.path.insert(0,folder)
    I=importlib.import_module('c_ispolnenie');B=importlib.import_module('c104_book')
    b=bars([100.,110.,121.,121.]);b.open=[100.,100.,110.,121.];b['div']=[0.,0.,.01,0.];b['den']=b.vremya.dt.normalize()
    p=np.array([0.,1.,1.,0.]);market={'bary':{'T':b},'bumagi':['T'],'stavka':pd.Series([.1],index=pd.to_datetime(['2020-01-02']))}
    monkeypatch.setattr(B,'finance',lambda:(types.SimpleNamespace(_plecho=lambda *args:None),I))
    t=B.assemble(market,{'T':p});expected=2*np.log(1.1)+.0087-.001
    assert t['dni'].net.sum()==pytest.approx(expected,abs=1e-14)
    assert t['dni'].komissiya.sum()==.001 and t['dni'].vhody.sum()==1
    assert len(t['best5_selected'])==1 and t['best5_ranking'].removed.all()
    assert abs(t['best5_reduced_days'].net.sum())<1e-14
    np.testing.assert_array_equal(t['rate'].date,market['stavka'].index.to_numpy())
    assert list(t['rate'].rate)==[.1]


@pytest.mark.parametrize('name,closes,index,A',CASES)
def test_own_six_reducers_and_execution_match_explicit_positive_oracles(name,closes,index,A):
    own=importlib.import_module('c104_independent');S=importlib.import_module('c104_spec');E=importlib.import_module('c104_execution')
    b=bars(closes);ctx=own.F.prepare(b);day=b.vremya.iloc[0].normalize()
    for key,value in dict(P=10.,S1=8.,R1=10.,R2=12.,atr20=A,vol20=20.).items():ctx['days'].loc[day,key]=value
    g=own.generate(b,name,context=ctx);a=S.generate(b,name,context=context(b,A=A))
    assert list(g['events'].signal_bar)==[index]
    for key in ['signal_bar','target','lower','eligible']:np.testing.assert_allclose(g['events'][key],a['events'][key],rtol=0,atol=1e-14,equal_nan=True)
    np.testing.assert_array_equal(own.execute(b,g,context=ctx),E.simulate(b,a)['position'])


def test_daily_levels_atr_q_use_completed_dates_and_zero_daily_volume():
    P=importlib.import_module('c104_patterns');own=importlib.import_module('c104_independent_patterns')
    dates=pd.bdate_range('2020-01-02',periods=23);parts=[]
    for day in dates[:-1]:
        x=bars([10.,10.],when=str(day+pd.Timedelta(hours=10)),volume=10.);x.high=11.;x.low=9.;parts.append(x)
    x=bars([10.,12.,12.],when=str(dates[-1]+pd.Timedelta(hours=11)),volume=10.);parts.append(x)
    b=pd.concat(parts,ignore_index=True);a=P.prepare(b);o=own.prepare(b);d=dates[-1]
    for ctx in (a,o):
        assert ctx['days'].loc[d,'atr20']==2. and ctx['days'].loc[d,'vol20']==20.
        assert ctx['days'].loc[d,'R1']==11. and ctx['days'].loc[d,'S1']==9.
    changed=b.copy();changed.loc[len(b)-1,['high','volume']]=[100.,999.]
    pd.testing.assert_series_equal(a['days'].loc[d],P.prepare(changed)['days'].loc[d])
    zero=b.copy();zero.loc[zero.vremya.dt.normalize().isin(dates[2:13]),'volume']=0.
    assert P.prepare(zero)['days'].loc[d,'vol20']==0. #11 zeros in prior20, not dropped


def test_mutated_current_day_atr_is_caught(monkeypatch):
    P=importlib.import_module('c104_patterns');original=P.prepare
    def future(raw):
        c=original(raw);d=c['standard'];c['days']['atr20']=(d.high-d.low).reindex(c['days'].index);return c
    monkeypatch.setattr(P,'prepare',future)
    with pytest.raises(AssertionError):test_daily_levels_atr_q_use_completed_dates_and_zero_daily_volume()


def test_mutated_future_volume_vwap_is_caught(monkeypatch):
    P=importlib.import_module('c104_patterns');original=P.prepare
    def future(raw):
        c=original(raw);b=c['bars'];q=b.vplus.groupby(b.den).transform('sum')
        c['vwap']=((b.typical*b.vplus).groupby(b.den).transform('sum')/q).to_numpy();return c
    monkeypatch.setattr(P,'prepare',future)
    case=next(x for x in CASES if x[0]=='S6-2')
    with pytest.raises(AssertionError):test_future_prices_volumes_never_change_past_events_or_positions(*case)


def test_mutated_ledger_fee_is_caught(monkeypatch):
    E=importlib.import_module('c104_execution');original=E.simulate
    def free(*args,**kwargs):
        r=original(*args,**kwargs);r['ledger']['fee']=0.;return r
    monkeypatch.setattr(E,'simulate',free)
    with pytest.raises(AssertionError):test_next_open_gap_both_highlow_barriers_and_entry_close_exit()


def test_mutated_reanchored_pair_metadata_is_caught(monkeypatch):
    S=importlib.import_module('c104_spec');original=S.generate
    def moved(raw,name,**kwargs):
        r=original(raw,name,**kwargs)
        if name=='S6-1':r['events']['anchor_low']=5;r['events']['lower']=7.
        return r
    monkeypatch.setattr(S,'generate',moved)
    with pytest.raises(AssertionError):test_dual_anchor_freezes_original_pair_even_after_deeper_confirmed_low()


def test_swing_current_and_previous_are_standard_and_early_cross_burns_quota():
    S=importlib.import_module('c104_spec');E=importlib.import_module('c104_execution')
    b=bars([9,11,9,11,11]);b.vremya=pd.to_datetime(['2020-01-02 06:50','2020-01-02 10:00','2020-01-02 10:10','2020-01-02 11:00','2020-01-02 11:10'])
    g=S.generate(b,'S5-3',context=context(b));assert list(g['events'].signal_bar)==[3]
    np.testing.assert_array_equal(E.simulate(b,g)['position'],[0,0,0,0,1])
    b.vremya=pd.to_datetime(['2020-01-02 10:00','2020-01-02 10:10','2020-01-02 10:20','2020-01-02 11:00','2020-01-02 11:10'])
    g=S.generate(b,'S5-3',context=context(b));assert list(g['events'].signal_bar)==[1]
    assert not E.simulate(b,g)['position'].any()


def test_four_public_engine_control_views_keep_arrays_aux_rate_without_hooks(monkeypatch):
    import types
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/diap'))
    B=importlib.import_module('c104_book');I=importlib.import_module('c_ispolnenie');U=importlib.import_module('c103_units')
    old=bars([.0071,.78,.8,.82]);old.vremya=pd.to_datetime(['2014-12-18 17:00','2015-01-20 10:00','2015-01-20 11:00','2015-01-21 10:00']);old['den']=old.vremya.dt.normalize();old['div']=0.
    normalized=U.adjust_bars(old,'IRAO');raw=pd.concat([normalized.iloc[:2],normalized.iloc[1:2].assign(vremya=pd.Timestamp('2015-01-20 10:30')),normalized.iloc[2:]],ignore_index=True)
    rate=pd.Series([.1,.1],index=pd.to_datetime(['2015-01-20','2015-01-21']))
    market=lambda b:dict(bary={'IRAO':b},bumagi=['IRAO'],stavka=rate)
    original,standard,full=market(old),market(normalized),market(raw)
    sentinel=object();calls=[];p=np.array([1.,1.,0.,1.]);E=types.SimpleNamespace(_Raschet=sentinel,_plecho=lambda *a:None)
    def engine(m,operation,**kwargs):
        assert E._Raschet is sentinel;calls.append(m)
        trades=I.sdelki_iz_pozicij(m['bary'],{'IRAO':p},{'IRAO':np.zeros(4,np.int8)})
        return {'pozicii':pd.DataFrame({'ticker':['IRAO']*4,'poz':p}), 'sdelki':trades,
                'sluzhebnoe':{'rank':pd.DataFrame({'ticker':['IRAO'],'rank':[1]})}}
    E.poschitat=engine;monkeypatch.setattr(B,'finance',lambda:(E,I));before=old.copy(deep=True)
    result=B.control_result(full,standard,original,{'fixed':True})
    assert calls==[original,standard] and E._Raschet is sentinel
    assert list(result['views'])==list(B.VIEW_NAMES)
    for n,name in enumerate(B.VIEW_NAMES):
        view=result['views'][name];t=view['tables']
        np.testing.assert_array_equal(t['positions'].position,[1,1,0,1] if n==0 else [0,0,0,1] if n<3 else [0,0,0,0,1])
        assert {'positions','dni','trades','events','ledger','rate','best5_ranking','best5_selected','best5_reduced_days','aux_rank'}<=set(t)
        assert view['metadata']['potential_events']=='unavailable_public_E_API'
        assert 'not potential events' in view['metadata']['transition_journal']
    pd.testing.assert_frame_equal(old,before);np.testing.assert_array_equal(p,[1,1,0,1])




def test_saved_money_is_validated_without_external_goal_file(monkeypatch):
    M=importlib.import_module('c104_saved_money');t,m,target=monetary_payload(monkeypatch)
    def forbidden():raise AssertionError('external goals read in saved verifier')
    monkeypatch.setattr(importlib.import_module('c_pokazateli'),'celi',forbidden)
    assert M.verify_view(t,m,'S5',target)


@pytest.mark.parametrize('bad',['wrong_scalar','ranking_value','partial_metrics'])
def test_initially_wrong_financial_evidence_rejected_even_with_valid_hashes(monkeypatch,bad):
    M=importlib.import_module('c104_saved_money');t,m,target=monetary_payload(monkeypatch)
    if bad=='wrong_scalar':m['dohodnost_pct']+=100.
    elif bad=='ranking_value':t['best5_ranking']['rezultat']+=100.
    else:del m['sharpe_ew']
    with pytest.raises((ValueError,AssertionError)):M.verify_view(t,m,'S5',target)


def test_production_public_verify_requires_all14_money_views_without_loading(tmp_path,monkeypatch):
    R=importlib.import_module('c104_reproduce');out=production_fixture(tmp_path,monkeypatch)
    def forbidden(*args,**kwargs):raise AssertionError('external input during production saved verify')
    monkeypatch.setattr(importlib.import_module('c103_inputs'),'load_markets',forbidden)
    monkeypatch.setattr(importlib.import_module('c_pokazateli'),'celi',forbidden)
    assert R.verify_artifacts(out)['saved_money_views']==14


PRODUCTION_VIEWS=[(f'{s}-{n}','primary') for s in ['S5','S6'] for n in [1,2,3]]+[(f'control_{s}',v) for s in ['S5','S6'] for v in ['original_unmasked_standard','original_cut_standard','normalized_cut_standard','normalized_cut_fullraw']]
@pytest.mark.parametrize('name,view',PRODUCTION_VIEWS)
@pytest.mark.parametrize('kind',['empty','partial'])
def test_production_public_verify_rejects_empty_partial_every_view(tmp_path,monkeypatch,name,view,kind):
    R=importlib.import_module('c104_reproduce');out=production_fixture(tmp_path,monkeypatch,name,view,kind)
    with pytest.raises(ValueError):R.verify_artifacts(out)


@pytest.mark.parametrize('name,closes,index,A',CASES)
def test_forward_share_unit_prefix_and_integrated_future_action(name,closes,index,A):
    U=importlib.import_module('c103_units');S=importlib.import_module('c104_spec');E=importlib.import_module('c104_execution')
    b=bars(closes);cut=len(b)-1;raw=b.copy();raw.loc[cut:,['open','high','low','close']]*=10;raw.loc[cut:,'volume']/=10
    action=dict(ticker='IRAO',effective_timestamp_moscow=str(raw.vremya.iloc[cut]),price_divisor=10,volume_multiplier=10,dividend_divisor=10)
    normalized=U.adjust_bars(raw,'IRAO',actions=[action]);pd.testing.assert_frame_equal(normalized.iloc[:cut],b.iloc[:cut])
    np.testing.assert_allclose(raw.close*raw.volume,normalized.close*normalized.volume,rtol=0,atol=1e-12)
    a=S.generate(b,name,context=context(b,A=A));z=S.generate(normalized,name,context=context(normalized,A=A))
    pd.testing.assert_frame_equal(a['events'][a['events'].signal_bar<cut].reset_index(drop=True),z['events'][z['events'].signal_bar<cut].reset_index(drop=True))
    np.testing.assert_array_equal(E.simulate(b,a)['position'],E.simulate(normalized,z)['position'])


@pytest.mark.parametrize('name,closes,index,A',CASES)
def test_actual_warmup_patterns_have_zero_positions_and_no_pending_entry(name,closes,index,A):
    S=importlib.import_module('c104_spec');E=importlib.import_module('c104_execution');own=importlib.import_module('c104_independent')
    b=bars(closes,when='2014-12-18 11:00');ctx=context(b,A=A);g=S.generate(b,name,context=ctx)
    assert len(g['events'])==1 and not E.simulate(b,g)['position'].any()
    o=own.generate(b,name,context=ctx);r=own.execute(b,o,trace=True)
    assert not r['position'].any() and not r['decisions'].scheduled.any()


def test_own_existing_output_guard_precedes_market_or_proof_reads(tmp_path,monkeypatch):
    own=importlib.import_module('c104_independent');sentinel=tmp_path/'sentinel';sentinel.write_text('preserved')
    def forbidden(*a,**k):raise AssertionError('loader/proof read before exclusive-output guard')
    monkeypatch.setattr(importlib.import_module('c103_inputs'),'load_markets',forbidden)
    monkeypatch.setattr(importlib.import_module('c104_reproduce'),'proof_guard',forbidden)
    monkeypatch.setattr(sys,'argv',['independent','--out',str(tmp_path)])
    with pytest.raises(FileExistsError):own.main()
    assert sentinel.read_text()=='preserved' and list(tmp_path.iterdir())==[sentinel]


@pytest.mark.parametrize('child',[False,True])
def test_own_money_journals_match_known_adapter_and_public_child_basis(tmp_path,monkeypatch,child):
    B=importlib.import_module('c104_independent_book');t,m,_=monetary_payload(monkeypatch)
    b=t['positions'].drop(columns=['ticker','bar','position']);p=t['positions'].position.to_numpy()
    market=dict(bary={'T':b},bumagi=['T'],stavka=pd.Series(t['rate'].rate.to_numpy(),index=pd.DatetimeIndex(t['rate'].date)))
    result=B.money_view(market,{'T':p},tmp_path/'view','S5',t['trades'] if child else None)
    for key in ['sharpe_ew','dohodnost_pct','prosadka_pct','without_best5','mera']:np.testing.assert_allclose(result['metrics'][key],m[key],rtol=0,atol=1e-10,equal_nan=True)
    assert result['metrics']['removed_best5']==1
    assert (tmp_path/'view/T_bar_book.parquet').is_file() and (tmp_path/'view/series_ranking.parquet').is_file()
