"""C112 independent synthetic qualification; no real readers or model fitting."""
import importlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

KRUGI = Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'
sys.path.insert(0, str(KRUGI))
OWN = importlib.import_module('c112_independent_actor')
AUTHOR = importlib.import_module('c112_execution')
SC = importlib.import_module('c112_independent_schema')
SOURCE = importlib.import_module('c112_independent_source')
ROLES = (OWN, AUTHOR)


def case(strategy='S5', date='2015-01-05', hour='11:00'):
    start = pd.Timestamp(f'{date} {hour}')
    times = list(pd.date_range(start, periods=6, freq='10min'))
    following = start.normalize()+pd.offsets.BDay(1)
    times += [following+pd.Timedelta(minutes=m) for m in (540, 600, 610, 630, 640)]
    raw = pd.DataFrame(dict(vremya=times, open=100., high=103., low=99.,
                            close=101., volume=100., zapret_div=False, div=0.))
    raw.loc[0, ['open', 'close']] = [100., 102.]
    raw.loc[1, ['low', 'close']] = [100., 101.]
    raw.loc[2, ['low', 'close']] = [98., 99.]
    event = dict(source_id=f'B0|{strategy}|T|{(start+pd.Timedelta(minutes=10)).isoformat()}',
        ticker='T', strategy=strategy, bar=0, signal_start=start,
        signal_time=start+pd.Timedelta(minutes=10), signal_date=start.normalize(),
        source_ready=True, quota_burned=True, common_ready=True, admission_ready=True,
        reason='ready', L_star=100., A14=1., Vbar20=20., C=102., volume=100.,
        Wstd=99.4, A20=1., Q0=1000., **{f'x{i}': 1. for i in range(4)},
        **{f'b{i}': 4 for i in range(4)})
    return dict(bars=raw, ticker='T'), dict(events=SC.frame('events', [event]), aux={})


def run(role, mechanism=1, strategy='S5', variant=None, **changes):
    context, generated = case(strategy, changes.pop('date', '2015-01-05'),
                              changes.pop('hour', '11:00'))
    for (bar, field), value in changes.items():
        context['bars'].loc[bar, field] = value
    result = role.simulate(context, generated, f'C112:{strategy}-{mechanism}', variant=variant)
    return context, generated, result


@pytest.mark.parametrize('role', ROLES)
@pytest.mark.parametrize('strategy', ('S5', 'S6'))
@pytest.mark.parametrize('mechanism,entry', ((1, 1), (2, 2), (3, 4)))
def test_six_positive_known_entry_and_cap(role, strategy, mechanism, entry):
    context, _, result = run(role, mechanism, strategy)
    cap = pd.Timestamp('2015-01-06 10:30' if strategy == 'S5' else '2015-01-06 10:10')
    expected = ((np.arange(len(result['position'])) >= entry)&
                (context['bars'].vremya < cap)).astype(float)
    np.testing.assert_array_equal(result['position'], expected)
    assert result['ledger'].fee.tolist() == [.0005, .0005]
    assert len(result['model_states']) == 0
    assert result['instructions'].acceptance_bar.tolist() == [entry-1]


@pytest.mark.parametrize('role', ROLES)
@pytest.mark.parametrize('body,dominance', ((0., 2.), (1., 0.), (0., 0.)))
def test_shape_strict_binary_boundaries(role, body, dominance):
    context, generated = case()
    c, low = 102., 100.
    context['bars'].loc[0, ['open', 'high', 'low', 'close']] = [c-body, 104.-dominance, low, c]
    result = role.simulate(context, generated, 'C112:S5-1')
    assert not result['position'].any()


@pytest.mark.parametrize('role', ROLES)
@pytest.mark.parametrize('low,volume,entry', ((100., 100., True), (99.999, 100., False),
                                           (100., 0., False)))
def test_fullbar_all_range_exact_next_and_zero_cancel(role, low, volume, entry):
    context, generated = case()
    context['bars'].loc[1, ['low', 'volume']] = [low, volume]
    result = role.simulate(context, generated, 'C112:S5-2')
    assert bool(result['position'].any()) == entry
    if entry:
        assert result['position'][1] == 0 and result['position'][2] == 1


@pytest.mark.parametrize('role', ROLES)
def test_retest_source_wick_not_touch_and_zero_skip(role):
    context, generated = case()
    context['bars'].loc[2, 'volume'] = 0.
    result = role.simulate(context, generated, 'C112:S5-3')
    assert not result['position'].any()
    context['bars'].loc[4, ['close', 'low']] = [99., 98.]
    context['bars'].loc[5, 'close'] = 102.
    result = role.simulate(context, generated, 'C112:S5-3')
    assert not result['position'].any()  # acceptance11:50, next date cancels pending


@pytest.mark.parametrize('role', ROLES)
@pytest.mark.parametrize('mechanism', (1, 2, 3))
def test_common_source_geometry_error_even_blocked_or_zero(role, mechanism):
    context, generated = case(date='2014-12-29')
    context['bars'].loc[0, 'open'] = 104.
    generated['events'].loc[0, ['common_ready', 'admission_ready']] = False
    with pytest.raises(ValueError, match='DOMAIN_ERROR') as error:
        role.simulate(context, generated, f'C112:S5-{mechanism}')
    assert hasattr(error.value, 'c112_partial')


@pytest.mark.parametrize('role', ROLES)
@pytest.mark.parametrize('mechanism', (2, 3))
@pytest.mark.parametrize('field,value', (('volume', -1.), ('volume', np.nan),
                                       ('high', np.inf), ('open', 104.)))
def test_followup_domain_before_volume_or_predicate_skip(role, mechanism, field, value):
    context, generated = case()
    context['bars'].loc[1, 'volume'] = 0.
    context['bars'].loc[1, field] = value
    with pytest.raises(ValueError, match='DOMAIN_ERROR'):
        role.simulate(context, generated, f'C112:S5-{mechanism}')


@pytest.mark.parametrize('role', ROLES)
@pytest.mark.parametrize('mechanism', (1, 2, 3))
def test_warmup_no_actual_state_or_model_fallback(role, mechanism):
    context, generated, result = run(role, mechanism, date='2014-12-29')
    assert not result['position'].any() and len(result['instructions']) == 0
    with pytest.raises(ValueError):
        role.simulate(context, generated, f'C112:S5-{mechanism}', models={})


@pytest.mark.parametrize('role', ROLES)
def test_gap_below_frozen_level_still_executes_and_fee(role):
    context, generated = case()
    context['bars'].loc[2, ['open', 'high', 'low', 'close']] = [80., 82., 79., 81.]
    result = role.simulate(context, generated, 'C112:S5-2')
    assert result['position'][2] == 1 and result['ledger'].price.iloc[0] == 80.


@pytest.mark.parametrize('role', ROLES)
def test_dividend_pending_cancel_without_fee(role):
    context, generated = case()
    context['bars'].loc[1, 'zapret_div'] = True
    result = role.simulate(context, generated, 'C112:S5-1')
    assert not result['position'].any() and len(result['ledger']) == 0


@pytest.mark.parametrize('role', ROLES)
@pytest.mark.parametrize('late,allowed', (('17:40', True), ('18:00', False)))
def test_s6_last_followup_closed_before_late_next_open(role, late, allowed):
    context, generated = case('S6', hour='16:40')
    raw = context['bars'].iloc[[0, 1, 2, 6, 7, 8, 9]].copy().reset_index(drop=True)
    raw.loc[2, 'vremya'] = pd.Timestamp('2015-01-05 '+late)
    context['bars'] = raw
    result = role.simulate(context, generated, 'C112:S6-2')
    assert bool(result['position'].any()) == allowed
    assert result['instructions'].acceptance_time.tolist() == [pd.Timestamp('2015-01-05 17:00')]


@pytest.mark.parametrize('role', ROLES)
def test_future_valid_edit_preserves_past_actions(role):
    context, generated = case()
    first = role.simulate(context, generated, 'C112:S5-3')
    context['bars'].loc[6:, ['open', 'high', 'low', 'close']] *= 2
    context['bars'].loc[6:, 'volume'] *= 17
    second = role.simulate(context, generated, 'C112:S5-3')
    np.testing.assert_array_equal(first['position'][:6], second['position'][:6])
    pd.testing.assert_frame_equal(first['instructions'], second['instructions'])


@pytest.fixture(scope='module', params=(False,True))
def generated_archive(tmp_path_factory,request):
    cash=request.param
    tmp_path=tmp_path_factory.mktemp('c112_both_'+str(cash))
    from c112_generated import markets, synthetic_provenance
    from c112_reproduce import operations
    from c112_reproduce import callbacks as author_callbacks
    from c112_independent import callbacks as own_callbacks, score_result
    from c112_stage import run_stage
    from c112_compare import compare_saved
    from c112_independent_spec import CENTRES
    full, standard, original, sources = markets(cash=cash)
    descriptors = operations()
    provenance = synthetic_provenance(full)
    outputs = {}
    for role, factory in (('author',author_callbacks),('independent',own_callbacks)):
        outputs[role] = tmp_path/role
        result = run_stage(outputs[role],factory(full,standard,original,descriptors),provenance,
            role=role,**({'scorer':score_result} if role == 'independent' else {}))
        for name in CENTRES:
            metrics = result[name]['primary']
            assert len(metrics['years']) == 7
            assert metrics['vhodov'] == 0 if cash else metrics['vhodov'] > 0
            if cash:assert metrics['sharpe_ew'] == 0
    report = compare_saved(outputs['author'],outputs['independent'])
    assert report['position_arrays'] == 238 and report['money_views'] == 14
    return outputs,report,cash


def test_generated_both(generated_archive):
    outputs,report,cash=generated_archive
    assert report['position_arrays']==238 and report['money_views']==14
    print('C112_BOTH_CASH_PASS' if cash else 'C112_BOTH_POSITIVE_PASS',flush=True)


@pytest.mark.parametrize('role', ROLES)
@pytest.mark.parametrize('mechanism,variant,entry', ((1,'BODY_ONLY',1),(1,'CLV_ONLY',1),
    (2,'K0',1),(2,'K2',None),(3,'R0',2),(3,'R2',None)))
def test_finite_variant_predicates_no_extra_search(role,mechanism,variant,entry):
    _,_,result = run(role,mechanism,variant=variant)
    observed = result['ledger'].loc[result['ledger'].x==1,'bar'].tolist()
    assert observed == ([] if entry is None else [entry])


@pytest.mark.parametrize('role', ROLES)
def test_retest_closed_equal_then_later_reclaim_not_samebar(role):
    ctx, gen = case()
    ctx['bars'].loc[1,['low','close']] = [99.,100.]
    result=role.simulate(ctx,gen,'C112:S5-3')
    assert result['instructions'].acceptance_bar.tolist()==[3]
    assert result['ledger'].bar.tolist()==[4,9]


@pytest.mark.parametrize('role', ROLES)
def test_wait_expiry_ignores_outside_window_HLC(role):
    ctx,gen=case('S6',hour='16:50')
    ctx['bars'].loc[1,['high','low','close']] = np.nan
    out=role.simulate(ctx,gen,'C112:S6-2')
    assert not out['position'].any() and out['waiting'].expired.any()


@pytest.mark.parametrize('role', ROLES)
def test_rightmark_keeps_open_campaign_and_entry_fee_only(role):
    ctx,gen=case()
    ctx['bars']=ctx['bars'].iloc[:3]
    out=role.simulate(ctx,gen,'C112:S5-1')
    assert out['ledger'].fee.tolist()==[.0005]
    assert out['campaigns'].status.tolist()==['open']
    assert out['campaigns'].exit_bar.isna().all()


@pytest.mark.parametrize('role', ROLES)
def test_cap_friday_entry_monday_weekend_missing_slot(role):
    ctx,gen=case(date='2015-01-09')
    ctx['bars'].loc[9:,'volume']=0.
    out=role.simulate(ctx,gen,'C112:S5-1')
    assert out['ledger'].timestamp.iloc[-1]==pd.Timestamp('2015-01-12 10:30')
    assert out['ledger'].fee.sum()==.001


@pytest.mark.parametrize('field,value', (('bar',1.),('source_ready',1),('source_id',14)))
def test_schema_exact_ids_and_flags_reject_coercion(field,value):
    _,gen=case();row=gen['events'].to_dict('records')[0];row[field]=value
    with pytest.raises(ValueError):SC.frame('events',[row])


def test_independent_pipeline_forbids_author_book_and_actor(monkeypatch):
    import c112_book,c112_execution,c104_book
    from c112_independent_book import central_result,score_result
    from c112_independent_fixtures import markets
    def forbidden(*args,**kwargs):raise AssertionError('author financial/action call')
    monkeypatch.setattr(c112_book,'central_result',forbidden)
    monkeypatch.setattr(c112_execution,'simulate',forbidden)
    monkeypatch.setattr(c104_book,'assemble',forbidden)
    full,*_=markets(sparse=True)
    result=central_result(full,'C112:S5-1')
    tables=result['views']['primary']['tables']
    assert tables['positions'].ticker.nunique()==17
    assert tables['ledger'].ticker.nunique()==1
    assert score_result(result,'S5')['primary']['vhodov']>0


@pytest.mark.parametrize('kind', ('middle_row','missing_start_success','metadata_variant','foreign_id'))
def test_saved_corruptions_without_strategy_rerun(generated_archive,tmp_path,kind):
    import json,shutil
    from c112_saved import verify_artifacts
    outputs,_,cash=generated_archive
    target=tmp_path/'broken';shutil.copytree(outputs['independent'],target)
    lifecycle=target/'lifecycle.jsonl'
    events=[json.loads(line) for line in lifecycle.read_text().splitlines()]
    success=next(e for e in events if e['status']=='SUCCESS' and e['name']=='C112:S5-1')
    manifest_path=target/success['manifest'];manifest=json.loads(manifest_path.read_text())
    view=manifest['views']['primary']
    if kind=='middle_row':
        path=target/view['artifacts']['positions']['path'];table=pd.read_parquet(path)
        table.drop(index=len(table)//2).to_parquet(path,index=False)
    elif kind=='missing_start_success':
        lifecycle.write_text('\n'.join(json.dumps(e) for e in events if e.get('attempt_id')!=success['attempt_id'])+'\n')
    else:
        if kind=='metadata_variant':view['metadata']['variant']='CLV_ONLY'
        else:manifest['name']='C112:S6-1'
        manifest_path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError,AssertionError,KeyError)):verify_artifacts(target)


def test_comparator_rejects_same_role_archive(generated_archive):
    from c112_compare import compare_saved
    outputs,_,_=generated_archive
    with pytest.raises(ValueError):compare_saved(outputs['author'],outputs['author'])


def test_own_first_source_oracle_and_burn_common_before_policy():
    from c112_source import prepare as native_prepare, generate as native_generate
    from c112_independent_fixtures import raw_one
    raw=raw_one()
    for strategy in ('S5','S6'):
        own=SOURCE.generate(SOURCE.prepare(raw,'T'),strategy)['events']
        native=native_generate(native_prepare(raw,'T'),strategy)['events']
        for field in ('source_id','bar','signal_time','quota_burned','admission_ready','L_star','A14','Vbar20','A20','Q0'):
            if pd.api.types.is_numeric_dtype(own[field]):
                np.testing.assert_allclose(own[field].to_numpy(float),native[field].to_numpy(float),rtol=0,atol=1e-12,equal_nan=True)
            else:pd.testing.assert_series_equal(own[field],native[field],check_dtype=False,check_names=False)
        # Truncation below common readiness cannot manufacture another first source.
        shortened=raw.iloc[:24*8+8]
        events=SOURCE.generate(SOURCE.prepare(shortened,'T'),strategy)['events']
        assert not events.signal_date.duplicated().any()


@pytest.mark.parametrize('role', ROLES)
def test_source_reject_burns_day_and_no_replacement(role):
    context,generated=case()
    context['bars'].loc[0,['open','close']]=[102.,101.]
    result=role.simulate(context,generated,'C112:S5-1')
    assert not result['position'].any() and len(result['events'])==1
    assert len(result['instructions'])==0


@pytest.mark.parametrize('role', ROLES)
def test_future_corrupt_unused_followup_after_intent_not_read(role):
    context,generated=case()
    context['bars'].loc[2,['high','low','close']]=np.nan
    out=role.simulate(context,generated,'C112:S5-1')
    assert out['instructions'].acceptance_bar.tolist()==[0]
    assert out['ledger'].bar.tolist()==[1,9]


def test_empty_financial_frame_rejected():
    from c112_independent_book import central_result
    with pytest.raises((ValueError,KeyError)):
        central_result(dict(bary={},dni=[],bumagi=[],stavka=pd.Series(dtype=float)),'C112:S5-1')


@pytest.mark.parametrize('module', ('c112_book','c112_independent_book'))
@pytest.mark.parametrize('bad', ('missing','empty','NaT','duplicate','reverse'))
def test_financial_calendar_required_before_preparation(module,bad):
    from c112_independent_fixtures import markets
    full,*_=markets()
    if bad=='missing':full.pop('dni')
    elif bad=='empty':full['dni']=pd.DatetimeIndex([])
    elif bad=='NaT':full['dni']=pd.DatetimeIndex([pd.NaT])
    elif bad=='duplicate':full['dni']=pd.DatetimeIndex([full['dni'][0]]*2)
    else:full['dni']=full['dni'][::-1]
    with pytest.raises(ValueError):
        importlib.import_module(module).central_result(full,'C112:S5-1')


def test_saved_only_forbids_source_actor_book_reexecution(generated_archive,monkeypatch):
    from c112_saved import verify_artifacts
    import c112_source,c112_execution,c112_book,c112_independent_book
    outputs,_,_=generated_archive
    def forbidden(*args,**kwargs):raise AssertionError('strategy rerun during saved verification')
    monkeypatch.setattr(c112_source,'generate',forbidden)
    monkeypatch.setattr(c112_execution,'simulate',forbidden)
    monkeypatch.setattr(c112_book,'central_result',forbidden)
    monkeypatch.setattr(c112_independent_book,'central_result',forbidden)
    for out in outputs.values():assert verify_artifacts(out)['production_views']==14


@pytest.mark.parametrize('kind', ('waiting_middle','ledger_cross_id','instructions_middle','metadata_variant'))
def test_saved_semantic_mutants_without_integrity_shortcut(generated_archive,kind):
    import json
    from c112_saved_trace import verify_trace
    outputs,_,cash=generated_archive
    root=outputs['independent']
    event=next(json.loads(s) for s in (root/'lifecycle.jsonl').read_text().splitlines()
        if json.loads(s).get('name')=='C112:S5-1' and json.loads(s)['status']=='SUCCESS')
    view=json.loads((root/event['manifest']).read_text())['views']['primary']
    tables={k:pd.read_parquet(root/r['path']) for k,r in view['artifacts'].items()}
    metadata=dict(view['metadata'])
    raw={t:f.reset_index(drop=True) for t,f in tables['positions'].groupby('ticker',sort=False)}
    if kind=='waiting_middle':tables['waiting']=tables['waiting'].drop(index=len(tables['waiting'])//2)
    elif kind=='metadata_variant':metadata['variant']='CLV_ONLY'
    elif cash:return
    elif kind=='ledger_cross_id':tables['ledger'].loc[0,'source_id']='foreign-source'
    else:tables['instructions']=tables['instructions'].iloc[1:]
    with pytest.raises((ValueError,AssertionError,KeyError)):
        verify_trace(tables,metadata,raw,'C112:S5-1')
