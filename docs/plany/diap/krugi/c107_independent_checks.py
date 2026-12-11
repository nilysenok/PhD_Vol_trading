"""Synthetic adversarial source mutations; copies only, never production sources."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from c107_independent_fixtures import (execution_fixture, training_fixture,
                                       teacher_fixture, features_fixture)

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE.parents[3]/'scripts/diap'))


def mutated(tmp_path, module, before, after):
    source = (BASE/('c107_'+module+'.py')).read_text()
    if source.count(before) != 1:
        raise AssertionError('mutation source anchor changed')
    path = tmp_path/(module+'_mutant.py')
    path.write_text(source.replace(before, after))
    spec = importlib.util.spec_from_file_location('c107_mutant_'+module, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def check_source_mutant(tmp_path, kind):
    if kind == 'entry_shift':
        module = mutated(tmp_path, 'execution', 'i == signal+1 and day >=', 'i == signal and day >=')
        frames, opp, fits = execution_fixture('S5-1')
        assert module.execute(frames, opp, fits, 'S5-1')['T00']['position'][12] != 1
    elif kind == 'fee':
        module = mutated(tmp_path, 'execution', 'fee=.0005*abs(target-state[\'x\'])',
                         'fee=0.*abs(target-state[\'x\'])')
        frames, opp, fits = execution_fixture('S5-1')
        assert module.execute(frames, opp, fits, 'S5-1')['T00']['ledger']['fee'].sum() != .001
    elif kind == 'v0_exit':
        module = mutated(tmp_path, 'execution', "array['volume'][i] > 0", "array['volume'][i] >= 0")
        frames, opp, fits = execution_fixture('S5-1')
        frames['T00'].loc[12, 'volume'] = 0.
        assert module.execute(frames, opp, fits, 'S5-1')['T00']['position'][13] != 1
    elif kind == 'annual_cutoff':
        module = mutated(tmp_path, 'training', '(frame.label_end < cutoff)', '(frame.label_end <= cutoff)')
        samples = training_fixture()
        samples.loc[0, 'label_end'] = pd.Timestamp('2015-01-01')
        assert module.fit_year(samples, 'S5-1', 2015)['valid']  # corrected path must nofit999
    elif kind == 'calendar_reset':
        module = mutated(tmp_path, 'teacher', 'mask = indices > 0', 'mask = indices > lo')
        raw, calendar, rates = teacher_fixture()
        assert abs(module.unit_excess(raw, calendar, rates, 3, 5)['y_exc']-.0037) > 1e-6
    elif kind == 'future_prefix':
        module = mutated(tmp_path, 'features',
            "context['end'].searchsorted(clock, side='right')", "context['end'].searchsorted(clock+np.timedelta64(60, 'm'), side='right')")
        frames, levels, day = features_fixture()
        before = module.noon_features(frames, levels, day)['T00']['features']
        for frame in frames.values():
            frame.loc[12:, ['high', 'low', 'close', 'volume']] = 9999.
        after = module.noon_features(frames, levels, day)['T00']['features']
        assert not np.array_equal(before, after)  # corrected prefix must remain EXACT
    else:
        raise AssertionError('unknown mutation')


def _compare_positive_stages(outputs):
    import json
    for name in ('S5-1', 'S5-2', 'S5-3', 'S6-1', 'S6-2', 'S6-3'):
        left, right = outputs['author'][name], outputs['independent'][name]
        for key in ('model_training',):
            a = left[key].sort_values(['year', 'selected_order']).reset_index(drop=True)
            b = right[key].sort_values(['year', 'selected_order']).reset_index(drop=True)
            assert a['sample_id'].tolist() == b['sample_id'].tolist()
            assert a['target_ticks'].tolist() == b['target_ticks'].tolist()
            np.testing.assert_array_equal(a[['b'+str(i) for i in range(8)]], b[['b'+str(i) for i in range(8)]])
        for year in range(2015, 2022):
            a = json.loads(left['model_trees'].set_index('year').loc[year, 'model_json'])
            b = json.loads(right['model_trees'].set_index('year').loc[year, 'model_json'])
            assert a['f0'] == b['f0'] and a['trees'] == b['trees']
        a, b = [v['positions'].sort_values(['ticker', 'bar']) for v in (left, right)]
        np.testing.assert_array_equal(a['position'], b['position'])
        a, b = [v['dni'].sort_values(['ticker', 'den']) for v in (left, right)]
        np.testing.assert_allclose(a[['net', 'eksp']], b[['net', 'eksp']], rtol=0, atol=1e-12)


def check_positive_production(tmp_path):
    import json
    from c107_independent_fixtures import positive_callbacks, lifecycle_provenance
    import c107_independent_pipeline as independent_pipeline
    import c107_independent_stage as checker
    import c107_pipeline as author_pipeline
    import c107_stage as author_stage
    outputs = {}
    for role, pipeline, stage in [('independent', independent_pipeline, checker),
                                   ('author', author_pipeline, author_stage)]:
        out = tmp_path/role
        stage.run_stage(out, positive_callbacks(pipeline.central_result), lifecycle_provenance(), role=role)
        print(f'C107_FAKE_POSITIVE_SAVED[{role}]={out}', flush=True)
        events = [json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
        outputs[role] = {}
        for event in events:
            if event['status'] != 'SUCCESS' or event['name'].startswith('control'):
                continue
            manifest = json.loads((out/event['manifest']).read_text())
            records = manifest['views']['primary']['artifacts']
            tables = {key: pd.read_parquet(out/record['path']) for key, record in records.items()}
            models = tables['model_years']
            first = models.loc[models['year'] == 2015].iloc[0]
            assert first['valid'] and first['n'] >= 1000
            if event['name'].endswith('-2'):
                assert min(first['positive_count'], first['negative_count']) >= 200
            positions = tables['positions']
            assert (positions.loc[pd.to_datetime(positions['vremya']).dt.year == 2015, 'position'] > 0).any()
            outputs[role][event['name']] = tables
        assert checker.verify(out)['views'] == 14
        import c107_reproduce as author_cli
        author_cli.verify_artifacts(out)
    _compare_positive_stages(outputs)


def check_failed_callback_lifecycle(tmp_path):
    import json
    import c104_artifacts as artifacts
    import c107_stage as implementation
    import c107_independent_stage as independent
    from c107_independent_fixtures import lifecycle_callbacks, lifecycle_provenance
    for role, module in [('author', implementation), ('independent', independent)]:
        callbacks = lifecycle_callbacks()
        seen = []
        def fail():
            seen.append('only_once')
            raise RuntimeError('synthetic callback failure')
        callbacks['control_S5'] = fail
        out = tmp_path/role
        with pytest.raises(RuntimeError, match='synthetic callback failure'):
            module.run_stage(out, callbacks, lifecycle_provenance(), role=role)
        events = [json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
        attempts = artifacts.lifecycle_attempts(events)
        assert len(attempts) == 1 and next(iter(attempts.values()))['terminal'] == 'ERROR'
        assert seen == ['only_once'] and len(list(out.glob('control_S5_*/START.json'))) == 1
        assert artifacts.verify(out, require_complete=False)['status'] == 'INCOMPLETE'
        with pytest.raises(FileExistsError):
            module.run_stage(out, callbacks, lifecycle_provenance(), role=role)


def check_resealed_semantic_missing(tmp_path):
    import json
    import c104_artifacts as artifacts
    import c107_independent_stage as checker
    from c107_independent_fixtures import lifecycle_callbacks, lifecycle_provenance, reseal
    out = tmp_path/'missing'
    checker.run_stage(out, lifecycle_callbacks(), lifecycle_provenance())
    from c107_independent_compare import compare
    assert compare(out)['status'] == 'DEFERRED'
    import c107_stage as implementation
    author_out = tmp_path/'author-completed'
    implementation.run_stage(author_out, lifecycle_callbacks(), lifecycle_provenance())
    assert compare(out, author_out)['status'] == 'PASS'
    path = next(out.glob('S5-1_*/manifest.json'))
    value = json.loads(path.read_text())
    del value['views']['primary']['artifacts']['paper_ledger']
    path.write_text(artifacts.canonical(value)+'\n')
    reseal(out)
    with pytest.raises(ValueError, match='missing semantic'):
        checker.verify(out)


def check_cli_guard_and_durable_boot_failure(tmp_path, monkeypatch):
    import json
    import c105_inputs
    import c107_reproduce as implementation
    import c107_independent_run as independent
    import c107_provenance as provenance
    import c104_artifacts as artifacts
    root = BASE.parents[3]
    calls = []
    def fail_loader():
        calls.append('etl')
        raise RuntimeError('synthetic injected ETL failure; no source read')
    monkeypatch.setattr(c105_inputs, 'load_markets', fail_loader)
    code = provenance.combined_sources()
    facts = set(provenance.contracts()) | {root/p for p in independent.FACTS}
    proof = dict(status='PASS', synthetic_guard_fixture=True,
        code_sha256={str(p.relative_to(root)): artifacts.file_sha(p) for p in code},
        contract_sha256={str(p.relative_to(root)): artifacts.file_sha(p) for p in facts},
        card_sha256=artifacts.file_sha(root/'docs/plany/diap/kartochki/C107.md'))
    from c107_independent_proof import environment
    proof['environment'] = environment()
    path = tmp_path/'guard-fixture-proof.json'
    path.write_text(json.dumps(proof))
    for role, run in [('author', implementation.run), ('independent', independent.production_run)]:
        out = tmp_path/role
        with pytest.raises((ValueError, PermissionError)):
            run(out, 'NO_GO', path)
        assert not out.exists() and not calls
        with pytest.raises(RuntimeError, match='synthetic injected ETL failure'):
            run(out, 'ROOT_GO_C107_SYNTHETICTESTONLY', path)
        events = [json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
        assert events[0]['status'] == 'RUN_START' and events[-1]['status'] == 'RUN_ERROR'
        assert not [r for r in events if r['status'] == 'START']
        assert not (out/'selected').exists()
        calls.clear()


def check_late_gap_and_overnight_execution():
    import c107_execution as implementation
    import c107_independent_execution as independent
    for case in ('late', 'overnight_entry', 'overnight_exit', 'gap_entry'):
        frames, opportunities, fits = execution_fixture('S5-1')
        day = opportunities['day'].iloc[0]
        for raw in frames.values():
            if case == 'late':
                raw.loc[12:, 'vremya'] = [day+pd.Timedelta(hours=18), day+pd.Timedelta(hours=18, minutes=10)]
            elif case == 'overnight_entry':
                raw.loc[12:, 'vremya'] = [day+pd.Timedelta(days=1, hours=10), day+pd.Timedelta(days=1, hours=10, minutes=10)]
            elif case == 'overnight_exit':
                raw.loc[13, 'vremya'] = day+pd.Timedelta(days=1, hours=10)
            else:
                raw.loc[12, ['open', 'high']] = 200.
        expected = independent.execute(frames, opportunities, fits, 'S5-1')
        actual = implementation.execute(frames, opportunities, fits, 'S5-1')
        for ticker in frames:
            np.testing.assert_array_equal(actual[ticker]['position'], expected[ticker]['position'])
        if case in ('late', 'overnight_entry'):
            assert actual['T00']['position'].sum() == 0 and actual['T00']['ledger'].empty
        else:
            assert actual['T00']['position'][12] == 1 and actual['T00']['position'][13] == 0
            assert actual['T00']['ledger']['fee'].sum() == .001


def check_finish_check_failure(tmp_path):
    import json
    import c107_stage as implementation
    import c107_independent_stage as independent
    from c107_independent_fixtures import lifecycle_callbacks, lifecycle_provenance
    def changed_inputs():
        raise ValueError('synthetic end-source mismatch')
    for role, module in [('author', implementation), ('independent', independent)]:
        out = tmp_path/role
        with pytest.raises(ValueError, match='synthetic end-source mismatch'):
            module.run_stage(out, lifecycle_callbacks(), lifecycle_provenance(), role=role,
                             finish_check=changed_inputs)
        events = [json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
        assert len([r for r in events if r['status'] == 'START']) == 8
        assert len([r for r in events if r['status'] == 'SUCCESS']) == 8
        assert events[-1]['status'] == 'RUN_ERROR'
        assert not (out/'completion.json').exists() and not (out/'result.json').exists()


def check_fake_year2022_generic_helpers():
    import c107_pipeline as implementation
    import c107_independent_pipeline as independent
    import c107_training as training
    from c107_independent_fixtures import positive_market
    from c107_independent_saved import verify_candidate
    for module in (implementation, independent):
        market = positive_market()
        for raw in market['bary'].values():
            mask = raw['vremya'].dt.year == 2015
            raw.loc[mask, 'vremya'] = raw.loc[mask, 'vremya'].map(lambda x: x.replace(year=2022))
            raw['den'] = raw['vremya'].dt.normalize()
        market['stavka'].index = pd.DatetimeIndex([t.replace(year=2022) if t.year == 2015 else t
                                                  for t in market['stavka'].index])
        result = module.central_result(market, 'S5-1')
        view = result['views']['primary']
        assert view['metadata']['policy_years'] == [2022]
        tables = view['tables']
        assert tables['model_years']['year'].tolist() == [2022]
        assert tables['model_years']['valid'].all() and (tables['positions']['position'] > 0).any()
        verify_candidate(tables, 'S5-1', policy_years=[2022])
        with pytest.raises(ValueError, match='development frame'):
            verify_candidate(tables, 'S5-1', policy_years=[2022], source_end='2021-12-30')
    samples = training_fixture()
    assert training.fit_year(samples, 'S5-1', 2022)['valid']
    samples.loc[0, 'label_end'] = pd.Timestamp('2022-01-01')
    strict = training.fit_year(samples, 'S5-1', 2022)
    assert not strict['valid'] and len(strict['selected_ids']) == 999
    check_fake_year2022_snapshot()


def check_fake_year2022_snapshot():
    import c107_execution as implementation
    import c107_independent_execution as independent
    from c107_independent_fixtures import rank_snapshot_fixture
    frames, opportunities, fits = rank_snapshot_fixture(True)
    for raw in frames.values():
        raw['vremya'] = raw['vremya'].map(lambda x: x.replace(year=x.year+6))
    opportunities['day'] = opportunities['day'].map(lambda x: x.replace(year=x.year+6))
    opportunities['signal_time'] = opportunities['signal_time'].map(lambda x: x.replace(year=x.year+6))
    opportunities['model_year'] += 6
    fits = {year+6: model for year, model in fits.items()}
    a = implementation.execute(frames, opportunities, fits, 'S5-3')
    b = independent.execute(frames, opportunities, fits, 'S5-3')
    for ticker in frames:
        np.testing.assert_array_equal(a[ticker]['position'], b[ticker]['position'])
    assert a['T00']['position'][1] == 1 and a['T00']['position'][4] == 0
    assert a['T00']['campaigns'].iloc[0]['model_year'] == 2021
