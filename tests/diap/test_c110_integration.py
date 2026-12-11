"""C110 small generated preflight; rich producer is a separately coordinated wave."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'docs/plany/diap/krugi'),str(ROOT/'scripts/diap')]


def test_own_root_guard_and_exclusive_output_precede_any_loader(tmp_path):
    from c110_independent import run
    def forbidden():raise AssertionError('loader must not execute')
    with pytest.raises(PermissionError):run(tmp_path/'new','wrong',tmp_path/'missing',loader=forbidden)
    assert not (tmp_path/'new').exists()
    old=tmp_path/'old';old.mkdir();marker=old/'marker';marker.write_bytes(b'old')
    with pytest.raises(FileExistsError):run(old,'C110_ROOT_GO',tmp_path/'missing',loader=forbidden)
    assert marker.read_bytes()==b'old'
    with pytest.raises(FileNotFoundError):run(tmp_path/'new','C110_ROOT_GO',tmp_path/'missing',loader=forbidden)
    assert not (tmp_path/'new').exists()


@pytest.fixture(scope='module')
def small_own():
    from c110_independent_fixtures import markets
    from c110_independent_book import SourceCache,central_result,CENTRES
    full,std,original,sources=markets(42);cache=SourceCache();results={}
    for name in CENTRES:results[name]=central_result(full,name,cache,years=range(2015,2022))
    return full,std,original,sources,results


@pytest.mark.parametrize('name',[f'S{s}-{m}' for s in (5,6) for m in (1,2,3)])
def test_short_genuine_source_papers_all_six_nonzero_cold_and_deterministic(small_own,name):
    _,_,_,_,results=small_own;view=results[name]['views']['primary'];tables=view['tables']
    assert tables['events'].source_id.is_unique and len(tables['events'])>0
    assert tables['positions'].position.isin([0.,1.]).all()
    warm=pd.to_datetime(tables['positions'].vremya).dt.year<2015
    assert (tables['positions'].loc[warm,'position']==0).all()
    assert (tables['ledger'].delta_x>0).any() and (tables['ledger'].delta_x<0).any()
    assert len(tables['modes'])==int((tables['ledger'].delta_x>0).sum())
    if name.endswith('3'):
        assert set(tables['modes']['mode'])=={'DETERMINISTIC'} and tables['model_states'].empty
    else:
        assert set(tables['modes']['mode'])=={'COLD_B0'}
        papers=tables['samples'];closed=papers[papers.status=='closed']
        assert 0<len(closed)<1000 and closed.sample_id.is_unique
        assert all(isinstance(v,str) for v in closed.utility_ticks)
        assert all(isinstance(v,str) for v in closed.ticks)
        assert np.isfinite(closed.y_exc.astype(float)).all()
        for value in tables['model_states'].model_json:assert json.loads(value) is None
        assert set(tables['model_states'].status)=={'COLD_TRAIN'}


def test_complete_teacher_schema_and_full_window_ledger_are_lossless(small_own):
    tables=small_own[-1]['S5-1']['views']['primary']['tables'];papers=tables['samples']
    required={'namespace','entry_time','exit_time','cap','nominal','rf_cost','ticks','utility_ticks','window_start','window_end'}
    assert required.issubset(papers)
    closed=papers[papers.status=='closed']
    assert (closed.namespace=='B0_whole_unit_paper').all()
    assert (pd.to_datetime(closed.label_end)==pd.to_datetime(closed.exit_time).dt.normalize()+pd.Timedelta(days=1)).all()
    ledger=tables['paper_ledger']
    assert {'delta_x','price','reason','old_x','x','fee'}.issubset(ledger)
    assert not ledger.duplicated(['sample_id','bar']).any()
    for key,rows in ledger.groupby('sample_id'):
        paper=papers.set_index('sample_id').loc[key]
        if paper.status=='closed':
            assert rows.bar.min()==paper.window_start and rows.bar.max()==paper.window_end-1
            assert rows.fee.sum()==.001


def test_small_eight_callbacks_fourteen_views_preserve_complete_financial_metrics(tmp_path,small_own):
    from c110_independent_fixtures import cash_control
    from c110_independent_stage import run_stage,verify_inventory
    from c104_provenance import target_snapshot
    full,std,original,_,results=small_own
    callbacks={n:lambda n=n:results[n] for n in results}
    callbacks.update({f'control_{s}':lambda:cash_control(full,std,original) for s in ('S5','S6')})
    p=dict(synthetic=True,target_csv=target_snapshot(ROOT/'docs/plany/diap/celi_chestnyj.csv'))
    out=tmp_path/'selected';run_stage(out,callbacks,p)
    checked=verify_inventory(out)
    assert checked['attempts']==8 and checked['saved_money_views']==14


def test_small_failure_is_durable_and_previous_success_survives(tmp_path):
    from c110_independent_stage import run_stage,ORDER
    def fail():raise ValueError('injected before policy computation')
    with pytest.raises(ValueError,match='injected'):
        run_stage(tmp_path/'selected',{n:fail for n in ORDER},{'synthetic':True})
    rows=[json.loads(line) for line in (tmp_path/'selected/lifecycle.jsonl').read_text().splitlines()]
    assert sum(r['status']=='START' for r in rows)==1
    assert sum(r['status']=='ERROR' for r in rows)==1
    assert not any(r['status']=='SUCCESS' for r in rows)


@pytest.mark.parametrize('name',[f'S{s}-{m}' for s in (5,6) for m in (1,2,3)])
def test_separate_saved_raw_native_replay_all_six(small_own,name):
    from c110_independent_saved_source import verify
    view=small_own[-1][name]['views']['primary']
    result=verify(view['tables'],name[:2],view['metadata']['input_bar_inventory'])
    assert result['source_events']==len(view['tables']['events'])>0


@pytest.mark.parametrize('mutation',['omit_event','x4','bin','unknown_ticker','fraction','raw_middle'])
def test_saved_source_corruption_rejects_even_with_other_tables_intact(small_own,mutation):
    from c110_independent_saved_source import verify
    view=small_own[-1]['S5-1']['views']['primary'];tables=dict(view['tables'])
    tables['events']=tables['events'].copy();tables['positions']=tables['positions'].copy()
    if mutation=='omit_event':tables['events']=tables['events'].iloc[1:]
    elif mutation=='x4':tables['events'].loc[0,'x0']+=.01
    elif mutation=='bin':tables['events'].loc[0,'b0']+=1
    elif mutation=='unknown_ticker':tables['events'].loc[0,'ticker']='UNKNOWN'
    elif mutation=='raw_middle':tables['positions']=tables['positions'].drop(7)
    else:tables['positions'].loc[0,'position']=.5
    if mutation=='fraction':
        # Candidate position domain is independent of native source derivation.
        from c110_independent_saved_source import verify_candidate_units
        with pytest.raises(ValueError):verify_candidate_units(tables['positions'])
    else:
        with pytest.raises(ValueError):verify(tables,'S5',view['metadata']['input_bar_inventory'])


@pytest.mark.parametrize('name',['S5-1','S5-2','S6-1','S6-2'])
def test_saved_whole_paper_full_interval_ledger_days_and_integer_targets(small_own,name):
    from c110_independent_saved_source import verify as source_verify
    from c110_independent_saved_papers import verify
    view=small_own[-1][name]['views']['primary'];tables=view['tables']
    raw=source_verify(tables,name[:2])['raw'];checked=verify(tables,raw)
    assert 0<checked['whole_closed']<1000 and checked['teacher_fit_calls']==0


@pytest.mark.parametrize('mutation',['target_float','target_tick','fee','day_net','availability','missing_day','duplicate_label','price','x4'])
def test_saved_whole_paper_corruptions_fail_closed(small_own,mutation):
    from c110_independent_saved_source import verify as source_verify
    from c110_independent_saved_papers import verify
    original=small_own[-1]['S5-1']['views']['primary']['tables'];tables=dict(original)
    for key in ('samples','paper_days','paper_ledger'):tables[key]=original[key].copy()
    index=tables['samples'].index[tables['samples'].status=='closed'][0]
    if mutation=='target_float':tables['samples'].loc[index,'ticks']=float(tables['samples'].loc[index,'ticks'])
    elif mutation=='target_tick':tables['samples'].loc[index,'ticks']=str(int(tables['samples'].loc[index,'ticks'])+1)
    elif mutation=='fee':tables['paper_ledger'].loc[0,'fee']+=.0001
    elif mutation=='day_net':tables['paper_days'].loc[0,'net']+=.01
    elif mutation=='availability':tables['samples'].loc[index,'label_end']+=pd.Timedelta(days=1)
    elif mutation=='missing_day':tables['paper_days']=tables['paper_days'].iloc[1:]
    elif mutation=='duplicate_label':tables['samples']=pd.concat([tables['samples'],tables['samples'].iloc[[index]]],ignore_index=True)
    elif mutation=='price':tables['paper_ledger'].loc[0,'price']+=1.
    else:tables['samples'].loc[index,'x0']+=.01
    raw=source_verify(original,'S5')['raw']
    with pytest.raises(ValueError):verify(tables,raw)


@pytest.mark.parametrize('name',['S5-1','S5-2','S6-1','S6-2'])
def test_saved_annual_cold_snapshot_full_payload_and_purge(small_own,name):
    from c110_independent_saved_models import verify
    tables=small_own[-1][name]['views']['primary']['tables'];snapshots=verify(tables,name)
    assert set(snapshots)==set(range(2015,2022)) and all(s['status']=='COLD_TRAIN' for s in snapshots.values())


@pytest.mark.parametrize('mutation',['ids','support','cutoff','cold_model','duplicate','payload','support_float','year_float'])
def test_saved_annual_snapshot_corruptions_fail_closed(small_own,mutation):
    from c110_independent_saved_models import verify
    original=small_own[-1]['S5-1']['views']['primary']['tables'];tables=dict(original)
    frame=original['model_states'].copy();tables['model_states']=frame
    if mutation=='ids':frame.loc[0,'selected_ids']='[]'
    elif mutation=='support':frame.loc[0,'n']+=1
    elif mutation=='cutoff':frame.loc[0,'cutoff']+=pd.Timedelta(days=1)
    elif mutation=='cold_model':frame.loc[0,'model_json']='{}'
    elif mutation=='duplicate':tables['model_states']=pd.concat([frame,frame.iloc[[0]]],ignore_index=True)
    elif mutation=='support_float':frame['n']=frame.n.astype(float)
    elif mutation=='year_float':frame['year']=frame.year.astype(float)
    else:frame.loc[0,'snapshot_json']=frame.loc[0,'snapshot_json'].replace('COLD_TRAIN','VALID')
    with pytest.raises(ValueError):verify(tables,'S5-1')


@pytest.fixture(scope='module')
def author_small(tmp_path_factory,small_own):
    from c110_stage import run_selected
    from c110_saved import verify_selected
    from c110_independent_fixtures import cash_control
    full,std,original,sources,results=small_own
    out=tmp_path_factory.mktemp('c110_author_small')/'selected'
    run_selected(out,full,std,original,sources,{'S5':{'synthetic_cash':True},'S6':{'synthetic_cash':True}},
        control_callback=lambda strategy:cash_control(full,std,original))
    checked=verify_selected(out)
    assert checked['production_views']==14 and checked['history_calls']==0
    return out


def test_author_small_production_and_saved_audit_match_own_six_cold_paths(tmp_path,small_own,author_small):
    from c110_independent_fixtures import cash_control
    from c104_artifacts import verify_table
    full,std,original,sources,results=small_own;out=author_small
    rows=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
    for row in rows:
        if row['status']!='SUCCESS' or row['name'].startswith('control'):continue
        manifest=json.loads((out/row['manifest']).read_text());name=row['name']
        author={k:verify_table(out,v) for k,v in manifest['views']['primary']['artifacts'].items()}
        own=results[name]['views']['primary']['tables']
        assert np.array_equal(author['positions'].position.to_numpy(),own['positions'].position.to_numpy())
        assert author['events'].source_id.tolist()==own['events'].source_id.tolist()
        if not name.endswith('3'):
            a=author['samples'].sort_values('sample_id');b=own['samples'].sort_values('sample_id')
            assert a.sample_id.tolist()==b.sample_id.tolist()
            assert np.array_equal(a.y_exc.astype(float),b.y_exc.astype(float),equal_nan=True)
            assert a.utility.fillna('NULL').tolist()==b.utility.fillna('NULL').tolist()
    from c110_independent_stage import run_stage
    from c110_independent_compare import compare
    from c104_provenance import target_snapshot
    callbacks={n:lambda n=n:results[n] for n in results}
    callbacks.update({f'control_{s}':lambda:cash_control(full,std,original) for s in ('S5','S6')})
    ownout=tmp_path/'own_selected';run_stage(ownout,callbacks,
        dict(synthetic=True,target_csv=target_snapshot(ROOT/'docs/plany/diap/celi_chestnyj.csv')))
    matching=compare(ownout,out)
    assert matching['arrays']==238 and matching['trained_scientific_heads']==0


@pytest.mark.parametrize('name',[f'S{s}-{m}' for s in (5,6) for m in (1,2,3)])
def test_saved_policy_decisions_and_clock_all_six(small_own,name):
    from c110_independent_saved_source import verify as raw_verify
    from c110_independent_saved_models import verify as model_verify
    from c110_independent_saved_trace import verify
    tables=small_own[-1][name]['views']['primary']['tables'];raw=raw_verify(tables,name[:2])['raw']
    snapshots={} if name.endswith('3') else model_verify(tables,name)
    assert verify(tables,raw,snapshots,name)['executed_transitions']>0


@pytest.mark.parametrize('mutation',['omit_fill','fee','prediction','selection','clock','position','mode'])
def test_saved_decision_clock_fill_corruptions_fail_closed(small_own,mutation):
    from c110_independent_saved_source import verify as raw_verify
    from c110_independent_saved_trace import verify
    original=small_own[-1]['S5-3']['views']['primary']['tables'];tables=dict(original)
    for key in ('executions','ledger','decisions','clock','positions','modes'):tables[key]=original[key].copy()
    if mutation=='omit_fill':
        tables['executions']=tables['executions'].iloc[1:];tables['ledger']=tables['ledger'].iloc[1:]
    elif mutation=='fee':
        for key in ('executions','ledger'):tables[key].loc[0,'fee']+=.0001
    elif mutation in ('prediction','selection'):
        selected=tables['decisions'].index[tables['decisions'].accepted][0]
        if mutation=='selection':tables['decisions'].loc[selected,'accepted']=False
        else:tables['decisions'].loc[selected,'mode']='COLD_B0'
    elif mutation=='clock':tables['clock'].loc[tables['clock'].V>0,'V']+=1.
    elif mutation=='position':tables['positions'].loc[tables['positions'].position>0,'position']=0.
    else:tables['modes']=tables['modes'].iloc[1:]
    raw=raw_verify(tables,'S5')['raw']
    with pytest.raises(ValueError):verify(tables,raw,{},'S5-3')


def fixture_proof(tmp_path):
    from c110_independent_provenance import bindings,FACTS,environment
    from c110_provenance import contracts
    from c104_artifacts import file_sha,canonical
    facts={str(p.relative_to(ROOT)):file_sha(p) for p in contracts()}
    facts.update({p:file_sha(ROOT/p) for p in FACTS})
    proof=dict(status='PASS',test_fixture_only=True,check=dict(command='pytest isolated proof-guard fixture',returncode=0,
        stdout='constructed synthetic authorization, not final prereg GO',stderr='',elapsed_seconds=0.),
        code_sha256=bindings(),contract_sha256=facts,environment=environment(),card_sha256=file_sha(ROOT/FACTS[0]))
    path=tmp_path/'fixture-proof.json';path.write_text(canonical(proof));return path


def test_own_guarded_small_bootstrap_all_six_and_full_saved_check(tmp_path,small_own):
    from c110_independent import run
    from c110_independent_saved import verify
    from c110_independent_fixtures import cash_control
    full,std,original,sources,_=small_own;proof=fixture_proof(tmp_path);out=tmp_path/'own_run'
    run(out,'C110_ROOT_GO',proof,loader=lambda:(full,std,original,sources),
        descriptors={'S5':{'synthetic_cash':True},'S6':{'synthetic_cash':True}},accounting_root=tmp_path/'accounting',
        control_callback=lambda strategy:cash_control(full,std,original))
    checked=verify(out)
    assert checked['attempts']==8 and checked['saved_money_views']==14 and len(checked['scientific'])==6
    assert checked['actual_market_reads']==0 and checked['policy_fit_calls']==0
    assert sum(len(pd.read_csv(p)) for p in (tmp_path/'accounting').glob('*.csv'))==8


@pytest.mark.parametrize('error',[ValueError,KeyboardInterrupt])
def test_own_bootstrap_loader_failure_is_durable_without_callbacks(tmp_path,error):
    from c110_independent import run
    proof=fixture_proof(tmp_path);out=tmp_path/'broken'
    def broken():raise error('injected bounded-loader failure')
    with pytest.raises(error):run(out,'C110_ROOT_GO',proof,loader=broken)
    failure=json.loads((out/'bootstrap_ERROR.json').read_text())
    assert failure['status']==('INTERRUPTED' if error is KeyboardInterrupt else 'ERROR')
    assert not (out/'bootstrap_SUCCESS.json').exists() and not (out/'selected').exists()


@pytest.fixture(scope='module')
def author_candidate(author_small):
    from c104_artifacts import verify_table
    out=author_small;provenance=json.loads((out/'provenance.json').read_text())['provenance']
    rows=[json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
    row=next(row for row in rows if row['status']=='SUCCESS' and row['name']=='S5-1')
    manifest=json.loads((out/row['manifest']).read_text());view=manifest['views']['primary']
    tables={key:verify_table(out,value) for key,value in view['artifacts'].items()}
    return tables,view['metadata'],provenance


@pytest.mark.parametrize('mutation',['fraction','source','omit_source','native','common_flag','raw_middle','label_float','day_fee','missing_day','model_float','cache_rate','duplicate_label'])
def test_author_production_saved_semantic_corruptions_fail_even_resealed(author_candidate,mutation):
    import copy
    from c110_saved import verify_candidate
    source,metadata,provenance=author_candidate;tables={k:v.copy() for k,v in source.items()};metadata=copy.deepcopy(metadata)
    if mutation=='fraction':tables['positions'].loc[0,'position']=.5
    elif mutation=='source':tables['events'].loc[0,'x0']+=.01
    elif mutation=='omit_source':tables['events']=tables['events'].iloc[1:]
    elif mutation=='native':tables['source_native'].loc[0,'R3']=123.
    elif mutation=='common_flag':tables['source_common'].loc[0,'A20_defined']=True
    elif mutation=='raw_middle':tables['positions']=tables['positions'].drop(7)
    elif mutation=='label_float':
        index=tables['samples'].index[tables['samples'].status=='closed'][0]
        tables['samples'].loc[index,'utility']=float(tables['samples'].loc[index,'utility'])
    elif mutation=='day_fee':tables['paper_days'].loc[0,'fee']+=.01
    elif mutation=='missing_day':tables['paper_days']=tables['paper_days'].iloc[1:]
    elif mutation=='model_float':
        value=json.loads(tables['model_states'].loc[0,'model_json'])
        assert value is None
        tables['model_states'].loc[0,'model_json']='{"n":1000.0}'
    elif mutation=='cache_rate':metadata['teacher_input_digest']='0'*64
    else:tables['samples']=pd.concat([tables['samples'],tables['samples'].iloc[[0]]],ignore_index=True)
    # pd.testing native/common equality uses AssertionError; both paths reject evidence.
    with pytest.raises((ValueError,AssertionError)):verify_candidate(tables,metadata,provenance,'S5-1')


@pytest.mark.parametrize('field',['entry_bar','timestamp','cap','cutoff'])
def test_author_entry_mode_journal_actual_membership_and_frozen_fields(author_candidate,field):
    from c110_saved import verify_candidate
    source,metadata,provenance=author_candidate;tables=dict(source)
    tables['modes']=source['modes'].copy()
    if field=='entry_bar':tables['modes'].loc[0,field]+=1
    else:tables['modes'].loc[0,field]+=pd.Timedelta(days=1)
    with pytest.raises((ValueError,AssertionError)):verify_candidate(tables,metadata,provenance,'S5-1')


@pytest.mark.parametrize('field',['entry_bar','timestamp','cap','cutoff','model_id'])
def test_own_entry_mode_journal_actual_membership_and_frozen_fields(small_own,field):
    from c110_independent_saved_source import verify as raw_verify
    from c110_independent_saved_models import verify as model_verify
    from c110_independent_saved_trace import verify
    original=small_own[-1]['S5-1']['views']['primary']['tables'];tables=dict(original)
    tables['modes']=original['modes'].copy()
    if field=='entry_bar':tables['modes'].loc[0,field]+=1
    elif field=='model_id':tables['modes'].loc[0,field]='wrong-entry-model'
    elif field=='cutoff':tables['modes'].loc[0,field]='2020-01-01'
    else:tables['modes'].loc[0,field]+=pd.Timedelta(days=1)
    raw=raw_verify(tables,'S5')['raw'];models=model_verify(tables,'S5-1')
    with pytest.raises(ValueError):verify(tables,raw,models,'S5-1')


def test_saved_raw_domain_rejects_negative_native_standard_volume(small_own):
    from c110_independent_saved_source import raw_frame
    frame=small_own[-1]['S5-1']['views']['primary']['tables']['positions']
    frame=frame[frame.ticker=='AFLT'].copy().reset_index(drop=True)
    frame.loc[0,'volume']=-1.
    with pytest.raises(ValueError):raw_frame(frame)
