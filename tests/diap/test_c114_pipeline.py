"""Independent generated C114 signal/state/book qualification; no real readers."""
from pathlib import Path
import sys
import json
import copy
import pandas as pd
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'),str(Path(__file__).resolve().parents[2]/'scripts/diap')]
import c114_independent_pipeline as OWN
import c114_pipeline as AUTHOR
from c114_independent_fixtures import markets
ROLES=(OWN,AUTHOR)


@pytest.fixture(scope='module')
def market():return markets()[0]


def changed(market):
    value=dict(market);value['bary']={t:b.copy(deep=True) for t,b in market['bary'].items()}
    return value


def signal_tables(role,market,name='C114:S5-1',h=30):
    return role.central_result(market,name,h=h)['views']['primary']['tables']


def target_date(market,kind=1):
    dates=pd.bdate_range('2015-01-05',periods=7)
    return dates[kind*2-1]


@pytest.mark.parametrize('strategy',('S5','S6'))
@pytest.mark.parametrize('mechanism',(1,2,3))
def test_known_native_events_exact_B0_and_schema(market,strategy,mechanism):
    name=f'C114:{strategy}-{mechanism}'
    a=signal_tables(AUTHOR,market,name);b=signal_tables(OWN,market,name)
    assert len(b['events'])==7 and (b['ledger'].x==1).sum()==7 and (b['ledger'].x==0).sum()==7
    assert b['events'].ticker.tolist()==['AFLT']*7
    for key in ('events','triples','decisions'):
        pd.testing.assert_frame_equal(a[key].sort_values(['ticker','bar']).reset_index(drop=True),
            b[key].sort_values(['ticker','bar']).reset_index(drop=True),check_dtype=False)
    events=b['events'];first=events.iloc[0]
    assert first.signal_start==target_date(market,mechanism)+pd.Timedelta(hours=11)
    assert first.source_id==f'C114|{strategy}|AFLT|{first.signal_time.isoformat()}|{name}|30'
    assert b['ledger'].bar.iloc[0]==first.bar+1 and b['ledger'].fee.eq(.0005).all()
    cap=b['ledger'].cap.iloc[0]
    assert cap.hour==10 and cap.minute==(30 if strategy=='S5' else 10)
    assert b['positions'].loc[b['positions'].vremya.dt.year<2015,'position'].eq(0).all()


@pytest.mark.parametrize('role',ROLES)
def test_h40_session_hole_and_h20_not_retimed(market,role):
    for h in (20,40):
        tables=signal_tables(role,market,h=h)
        first=tables['events'].iloc[0]
        expected='11:00' if h==20 else '11:20'
        assert first.signal_start.strftime('%H:%M')==expected
        assert first.source_id.endswith('|'+str(h))
        if h==40:
            row=tables['triples'].loc[(tables['triples'].ticker=='AFLT')&(tables['triples'].bar==first.bar-2)].iloc[0]
            assert row.i0==-1 and not row.complete and not row.hit


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('available',(7,8))
def test_peer_minimum_and_same_mask_both_legs(market,role,available):
    value=changed(market);date=target_date(market);start=date+pd.Timedelta(hours=11)
    peers=[t for t in sorted(value['bary']) if t!='AFLT'];retained=set(peers[:available])
    for ticker in peers[available:]:
        b=value['bary'][ticker];value['bary'][ticker]=b.loc[b.vremya!=start-pd.Timedelta(minutes=30)].copy()
    tables=signal_tables(role,value)
    bar=int(value['bary']['AFLT'].index[value['bary']['AFLT'].vremya==start][0])
    row=tables['triples'].loc[(tables['triples'].ticker=='AFLT')&(tables['triples'].bar==bar)].iloc[0]
    expected=sum(1<<i for i,t in enumerate(sorted(value['bary'])) if t in retained)
    assert row.n==available and row.peers==expected and row.sa==-available and row.sb==available
    assert row.hit==(available==8)
    assert not(row.peers&1)


@pytest.mark.parametrize('role',ROLES)
def test_v0_keeps_index_equal_prices_vote_zero(market,role):
    value=changed(market);date=target_date(market);start=date+pd.Timedelta(hours=11)
    raw=value['bary']['AFLT'];raw.loc[raw.vremya==start-pd.Timedelta(minutes=30),'volume']=0.
    tables=signal_tables(role,value)
    bar=int(raw.index[raw.vremya==start][0]);r=tables['triples'].loc[(tables['triples'].ticker=='AFLT')&(tables['triples'].bar==bar)].iloc[0]
    assert r.i1>=0 and not r.complete and r.a==r.b==0
    assert r.n==16 and r.sa==-16 and r.sb==16


@pytest.mark.parametrize('role',ROLES)
def test_equal_peer_balance_not_majority_and_own_price_excluded(market,role):
    value=changed(market);date=target_date(market);start=date+pd.Timedelta(hours=11)
    peers=[t for t in sorted(value['bary']) if t!='AFLT']
    for ticker in peers[:8]:
        b=value['bary'][ticker]
        b.loc[b.vremya==start-pd.Timedelta(hours=1),['open','high','low','close']]=[50.,51.,49.,50.]
    tables=signal_tables(role,value);bar=int(value['bary']['AFLT'].index[value['bary']['AFLT'].vremya==start][0])
    r=tables['triples'].loc[(tables['triples'].ticker=='AFLT')&(tables['triples'].bar==bar)].iloc[0]
    assert r.sa==0 and r.sb==16 and r.hit
    value['bary']['AFLT'].loc[value['bary']['AFLT'].vremya==start-pd.Timedelta(hours=1),['open','high','low','close']]=[70.,71.,69.,70.]
    again=signal_tables(role,value)['triples'];r2=again.loc[(again.ticker=='AFLT')&(again.bar==bar)].iloc[0]
    assert (r.peers,r.sa,r.sb)==(r2.peers,r2.sa,r2.sb)


@pytest.mark.parametrize('role',ROLES)
def test_ticker_permutation_and_future_valid_edit_preserves_past(market,role):
    value=changed(market);value['bary']=dict(reversed(list(value['bary'].items())))
    baseline=signal_tables(role,market)
    for b in value['bary'].values():b.loc[b.vremya.dt.year>=2021,['open','high','low','close']]*=2
    changed_tables=signal_tables(role,value)
    for key in ('events','triples','decisions'):
        earlier=lambda f:f.loc[f.ticker=='AFLT'].loc[f.bar<500].reset_index(drop=True)
        pd.testing.assert_frame_equal(earlier(baseline[key]),earlier(changed_tables[key]),check_dtype=False)


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('field,value',(('high',np.nan),('volume',-1.),('low',10000.),('open',-1.)))
def test_late_domain_error_keeps_prior_sources_and_opens(market,role,field,value):
    broken=changed(market);start=target_date(market)+pd.Timedelta(hours=11,minutes=20)
    frame=broken['bary']['AFLT'];frame.loc[frame.vremya==start,field]=value
    with pytest.raises(ValueError) as error:role.central_result(broken,'C114:S5-1')
    partial=error.value.c114_partial
    assert {'triples','events','decisions','ledger'}.issubset(partial)
    assert len(partial['events'])>=1 and (partial['ledger'].x==1).sum()>=1
    assert (partial['events'].signal_time<=start).all()


@pytest.mark.parametrize('role',ROLES)
def test_open_not_required_ten_minute_grid(market,role):
    value=changed(market);start=target_date(market)+pd.Timedelta(hours=11)
    b=value['bary']['AFLT'];idx=b.index[b.vremya==start+pd.Timedelta(minutes=10)][0]
    # Replace next row by a later non-grid open, with no overlapping bars.
    b.loc[idx,'vremya']=start+pd.Timedelta(minutes=11)
    b.drop(index=b.index[b.vremya==start+pd.Timedelta(minutes=20)],inplace=True)
    tables=signal_tables(role,value)
    assert tables['ledger'].timestamp.iloc[0]==start+pd.Timedelta(minutes=11)


@pytest.mark.parametrize('role',ROLES)
def test_domain_even_warmup_and_zero_peer_before_selection(market,role):
    value=changed(market);b=value['bary']['ALRS'];b.loc[0,'volume']=0.;b.loc[0,'high']=np.inf
    with pytest.raises(ValueError) as error:role.central_result(value,'C114:S5-1')
    assert hasattr(error.value,'c114_partial')


def test_own_defined_indicator_not_clean_warmup(market):
    from c114_independent_source import ready_levels
    cache=OWN.SourceCache();cache.source(market,'C114:S5-1',30)
    ctx=copy.deepcopy(cache.contexts['AFLT']);at=ctx['standard'].index[ctx['standard'].native_history>=21][0]
    for key in ('R3','A14','Vbar20','A20','Q0','Wstd'):
        bad=copy.deepcopy(ctx);bad['standard'].loc[at,key]=np.inf
        with pytest.raises(ValueError):ready_levels(bad,'S5')


@pytest.mark.parametrize('role',ROLES)
def test_v0_actual_open_gap_div_and_no_replacement(market,role):
    start=target_date(market)+pd.Timedelta(hours=11)
    value=changed(market);b=value['bary']['AFLT'];entry=start+pd.Timedelta(minutes=10)
    b.loc[b.vremya==entry,['open','high','low','close','volume']]=[50.,51.,49.,50.,0.]
    tables=signal_tables(role,value)
    assert tables['ledger'].price.iloc[0]==50. and tables['ledger'].timestamp.iloc[0]==entry
    assert tables['ledger'].fee.iloc[0]==.0005
    b.loc[b.vremya==entry,'zapret_div']=True
    cancelled=signal_tables(role,value)
    assert not cancelled['ledger'].timestamp.eq(entry).any()
    day=cancelled['events'].loc[cancelled['events'].signal_date==start.normalize()]
    assert len(day)==1  # already consumed first qualifying source, no later retry


@pytest.mark.parametrize('role',ROLES)
def test_clock_boundaries_futurebar_v0_and_latefill(market,role):
    from c114_independent_fixtures import raw
    value=changed(market);date=target_date(market)
    # Shift the target-day STANDARD trace later, preserving exact triple start times.
    for ticker,b in value['bary'].items():
        mask=b.vremya.dt.normalize()==date
        b.loc[mask,'vremya']+=pd.Timedelta(hours=6)
        b.sort_values('vremya',inplace=True);b.reset_index(drop=True,inplace=True)
    value.pop('setka',None)
    s5=signal_tables(role,value,'C114:S5-1');s6=signal_tables(role,value,'C114:S6-1')
    assert s5['events'].loc[s5['events'].signal_date==date].signal_start.tolist()==[date+pd.Timedelta(hours=17)]
    assert s6['events'].loc[s6['events'].signal_date==date].empty


@pytest.mark.parametrize('role',ROLES)
def test_ipo_prefix_without_quotes_has_no_vote(market,role):
    value=changed(market)
    peers=[t for t in sorted(value['bary']) if t!='AFLT']
    for ticker in peers[:8]:value['bary'][ticker]=value['bary'][ticker].loc[value['bary'][ticker].vremya.dt.year>=2016]
    tables=signal_tables(role,value)
    date=target_date(market);bar=int(value['bary']['AFLT'].index[value['bary']['AFLT'].vremya==date+pd.Timedelta(hours=11)][0])
    row=tables['triples'].loc[(tables['triples'].ticker=='AFLT')&(tables['triples'].bar==bar)].iloc[0]
    assert row.n==8 and row.hit


@pytest.mark.parametrize('role',ROLES)
def test_unfilled_source_next_date_cancellation_has_no_new_source(market,role):
    value=changed(market);date=target_date(market);start=date+pd.Timedelta(hours=11)
    b=value['bary']['AFLT'];value['bary']['AFLT']=b.loc[~((b.vremya.dt.normalize()==date)&(b.vremya>start))]
    tables=signal_tables(role,value)
    event=tables['events'].loc[(tables['events'].ticker=='AFLT')&(tables['events'].signal_date==date)].iloc[0]
    decision=tables['decisions'].loc[tables['decisions'].source_id==event.source_id]
    assert len(decision)==1 and decision.selected.iloc[0]
    cancelled=tables['cancellations'].loc[tables['cancellations'].source_id==event.source_id]
    assert len(cancelled)==1 and cancelled.reason.iloc[0]=='fill_guard'
    assert cancelled.timestamp.iloc[0].normalize()>date
    assert not tables['ledger'].source_id.eq(event.source_id).any()


@pytest.fixture(scope='module',params=(False,True))
def both_archive(tmp_path_factory,request):
    from c114_generated import markets,synthetic_provenance
    from c114_reproduce import operations
    from c114_stage import run_stage
    from c114_compare import compare_saved
    cash=request.param;out=tmp_path_factory.mktemp('c114_both_'+str(cash))
    full,standard,original,_=markets(cash=cash);descriptors=operations();outputs={}
    for role,module in (('author',AUTHOR),('independent',OWN)):
        outputs[role]=out/role
        result=run_stage(outputs[role],module.callbacks(full,standard,original,descriptors),
            synthetic_provenance(full),role=role,scorer=module.score_result)
        for name in OWN.CENTRES:
            metrics=result[name]['primary'];assert len(metrics['years'])==7
            if cash:assert metrics['vhodov']==0 and metrics['sharpe_ew']==0
            else:assert metrics['vhodov']>0
    comparison=compare_saved(outputs['author'],outputs['independent'])
    assert comparison['money_views']==14 and comparison['position_arrays']==238
    return outputs,comparison,cash


def test_generated_both(both_archive):
    _,compared,cash=both_archive
    assert compared['money_views']==14 and compared['position_arrays']==238
    print('C114_BOTH_CASH_PASS' if cash else 'C114_BOTH_POSITIVE_PASS',flush=True)


def primary(out):
    events=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
    event=next(e for e in events if e['status']=='SUCCESS' and e['name']=='C114:S5-1')
    return out/event['manifest']


@pytest.mark.parametrize('which',('positions','events','triples','decisions','ledger','cancellations'))
def test_saved_corruptions_no_strategy_repeat(both_archive,tmp_path,which):
    import shutil
    from c114_saved import verify_artifacts
    outputs,_,_=both_archive;target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    manifest=json.loads(primary(target).read_text());record=manifest['views']['primary']['artifacts'][which]
    path=target/record['path'];frame=pd.read_parquet(path)
    if len(frame):frame=frame.drop(index=len(frame)//2)
    else:frame['foreign']=[]
    frame.to_parquet(path,index=False)
    with pytest.raises((ValueError,AssertionError)):verify_artifacts(target)


@pytest.mark.parametrize('which',('mask_self','wrong_mask','first','complete','level','event_id','decision_time','ledger_fee'))
def test_resealed_leaf_corruptions(both_archive,which):
    from c114_saved_policy import verify_policy
    outputs,_,cash=both_archive;root=outputs['independent']
    view=json.loads(primary(root).read_text())['views']['primary']
    tables={k:pd.read_parquet(root/r['path']) for k,r in view['artifacts'].items()}
    raw={t:f.reset_index(drop=True) for t,f in tables['positions'].groupby('ticker',sort=False)}
    rows=tables['triples'];i=rows.index[(rows.ticker=='AFLT')&rows.ready][0]
    if which=='mask_self':rows.loc[i,'peers']|=1
    elif which=='wrong_mask':rows.loc[i,'peers']^=2
    elif which in ('first','complete','level'):rows.loc[i,which]=not bool(rows.loc[i,which])
    elif cash:return
    elif which=='event_id':tables['events'].loc[0,'source_id']='foreign-source'
    elif which=='decision_time':tables['decisions'].loc[0,'decision_time']+=pd.Timedelta(minutes=1)
    else:tables['ledger'].loc[0,'fee']+=.00001
    with pytest.raises((ValueError,AssertionError,KeyError)):
        verify_policy(tables,view['metadata'],raw,'C114:S5-1')


def test_saved_only_no_source_or_execution_or_book(both_archive,monkeypatch):
    from c114_saved import verify_artifacts
    import c114_votes,c114_independent_source,c107_independent_book,c104_book
    def forbidden(*args,**kwargs):raise AssertionError('Saved verifier recomputed strategy')
    for module,name in ((AUTHOR,'central_result'),(OWN,'central_result'),(AUTHOR,'simulate'),(OWN,'simulate'),
        (c114_votes,'vote'),(c114_independent_source,'generate'),(c107_independent_book,'assemble'),(c104_book,'assemble')):
        monkeypatch.setattr(module,name,forbidden)
    outputs,_,_=both_archive
    for out in outputs.values():assert verify_artifacts(out)['production_views']==14


@pytest.mark.parametrize('role',ROLES)
def test_late_error_stage_attempt_partials(market,tmp_path,role):
    from c114_stage import guarded
    from c114_store import RunStore
    from c114_generated import synthetic_provenance
    from c104_artifacts import file_sha
    value=changed(market);b=value['bary']['AFLT'];start=target_date(market)+pd.Timedelta(hours=11,minutes=20)
    b.loc[b.vremya==start,'high']=np.nan
    name='C114:S5-1';store=RunStore(tmp_path/role.__name__,dict(synthetic_provenance(market),role='independent' if role is OWN else 'author'))
    with pytest.raises(ValueError):
        store.evaluate(name,'S5',lambda:guarded(lambda:role.central_result(value,name),name,store))
    events=[json.loads(line) for line in (store.root/'lifecycle.jsonl').read_text().splitlines()]
    starts=[r for r in events if r['status']=='START'];errors=[r for r in events if r['status']=='ERROR'];partials=[r for r in events if r['status']=='PARTIAL_TRACE']
    assert len(starts)==len(errors)==len(partials)==1
    partial=json.loads((store.root/partials[0]['manifest']).read_text())
    assert partial['attempt_id']==starts[0]['attempt_id']==errors[0]['attempt_id']
    assert {'events','triples','decisions','ledger'}.issubset(partial['artifacts'])
    assert len(pd.read_parquet(store.root/partial['artifacts']['ledger']['path']))>0
    for r in partial['artifacts'].values():assert file_sha(store.root/r['path'])==r['sha256']
    assert not (store.root/'completion.json').exists()


@pytest.mark.parametrize('role',ROLES)
def test_finite_input_indicator_overflow_is_ERROR(market,role):
    value=changed(market)
    for b in value['bary'].values():b[['open','high','low','close']]=1e308
    with np.errstate(over='ignore',invalid='ignore'):
        with pytest.raises(ValueError) as error:role.central_result(value,'C114:S5-1')
    assert hasattr(error.value,'c114_partial')


@pytest.mark.parametrize('role',ROLES)
def test_peers_disjoint_leg_masks_intersection_and_no_early_quota_burn(market,role):
    value=changed(market);start=target_date(market)+pd.Timedelta(hours=11)
    peers=[t for t in sorted(value['bary']) if t!='AFLT']
    for i,ticker in enumerate(peers):
        missing=start-pd.Timedelta(minutes=60 if i<8 else 30)
        b=value['bary'][ticker];value['bary'][ticker]=b.loc[b.vremya!=missing]
    tables=signal_tables(role,value)
    bar=int(value['bary']['AFLT'].index[value['bary']['AFLT'].vremya==start][0])
    r=tables['triples'].loc[(tables['triples'].ticker=='AFLT')&(tables['triples'].bar==bar)].iloc[0]
    assert r.n==r.peers==r.sa==r.sb==0 and not r['first']
    event=tables['events'].loc[(tables['events'].ticker=='AFLT')&(tables['events'].signal_date==start.normalize())].iloc[0]
    assert event.signal_start==start+pd.Timedelta(minutes=10)


@pytest.mark.parametrize('role',ROLES)
@pytest.mark.parametrize('bad',('h_bool','h25','years_missing','calendar_duplicate','calendar_missing'))
def test_calendar_policy_and_h_contract(market,role,bad):
    value=changed(market);options={}
    if bad=='h_bool':options['h']=True
    elif bad=='h25':options['h']=25
    elif bad=='years_missing':options['years']=list(range(2016,2022))
    elif bad=='calendar_duplicate':value['dni']=value['dni'].append(value['dni'][-1:])
    else:value.pop('dni')
    with pytest.raises(ValueError):role.central_result(value,'C114:S5-1',**options)
