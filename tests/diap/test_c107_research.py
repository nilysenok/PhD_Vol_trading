"""Synthetic-only C107 contract checks, independently authored."""
from pathlib import Path
import importlib
import math
import sys
import numpy as np
import pytest

KRUGI = Path(__file__).resolve().parents[2] / 'docs/plany/diap/krugi'
sys.path.insert(0, str(KRUGI))
import c107_independent_fit as oracle
from c107_independent_fixtures import (xor_train, teacher_fixture, features_fixture,
                                        training_fixture, execution_fixture)


def author(name):
    return importlib.import_module('c107_' + name)


@pytest.mark.parametrize('total,n,expected', [
    (1, 2, 0), (3, 2, 2), (5, 2, 2), (7, 2, 4),
    (-1, 2, 0), (-3, 2, -2), (-5, 2, -2),
    (10**100 + 1, 2, 5 * 10**99), (1, 3, 0), (-2, 3, -1),
])
def test_integer_ties_known_answers(total, n, expected):
    assert oracle.round_even_ratio(total, n) == expected
    assert author('models').round_even_ratio(total, n) == expected


def test_bins_exact_edges_nonfinite_and_targets():
    module = author('models')
    rows = [[0.] * 8]
    for feature, edges in enumerate(oracle.EDGES):
        for edge in edges:
            for value in (math.nextafter(edge, -math.inf), edge,
                          math.nextafter(edge, math.inf)):
                row = [0.] * 8
                row[feature] = value
                rows.append(row)
    expected = oracle.bin_features(rows)
    assert np.asarray(module.bin_features(np.array(rows))).tolist() == expected
    assert expected[0] == [3, 3, 3, 0, 3, 3, 3, 3]
    values = [-.000000025, -.000000005, 0., .000000005, .000000025, .0015]
    for binary in (False, True):
        assert list(module.target_ticks(values, binary=binary)) == oracle.target_ticks(values, binary)
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises((ValueError, FloatingPointError)):
            module.bin_features(np.array([[bad] * 8]))
        with pytest.raises((ValueError, FloatingPointError, OverflowError)):
            module.target_ticks([bad])
    with pytest.raises((ValueError, FloatingPointError, OverflowError)):
        module.target_ticks([1e308])


def compare_fit(module, rows, targets, **kwargs):
    expected = oracle.fit_integer(rows, targets, **kwargs)
    actual = module.fit_integer(np.asarray(rows, dtype=np.uint8), targets, **kwargs)
    assert actual['f0'] == expected['f0']
    assert actual['trees'] == expected['trees']
    assert len(actual['trees']) == kwargs.get('stages', 32)
    assert list(module.predict_integer(actual, np.array(rows))) == oracle.predict_integer(expected, rows)
    return actual


def test_full_depth_fit_independent_ties_and_repeatability():
    rows, targets = xor_train()
    model = compare_fit(author('models'), rows, targets)
    assert model['trees'][0]['feature'] == 0  # duplicate feature2 tie
    assert model['trees'][0]['boundary'] == 0  # same partition boundaries0..6
    assert model['trees'][0]['left']['feature'] == 1
    assert model['trees'][0]['right']['feature'] == 1
    assert model == author('models').fit_integer(np.array(rows), targets)


def test_constant_zero_gain_no_early_stop_and_minleaf():
    rows = [[i % 8] * 8 for i in range(199)]
    targets = [i * 3 for i in range(199)]
    model = compare_fit(author('models'), rows, targets)
    assert all(set(tree) == {'leaf'} for tree in model['trees'])
    constant = compare_fit(author('models'), [[0] * 8] * 400, [7] * 400)
    assert constant['f0'] == 7
    assert constant['trees'] == [{'leaf': 0}] * 32


def test_arbitrary_precision_gain_and_negative_half_updates():
    rows, targets = xor_train()
    compare_fit(author('models'), rows, [t * 10**30 for t in targets], stages=3)
    compare_fit(author('models'), [[0] * 8] * 100 + [[7] * 8] * 100,
                [-2] * 100 + [2] * 100, stages=2)


def test_exact_node_membership_trace():
    import hashlib
    rows, targets = xor_train()
    reference = oracle.fit_integer(rows, targets, stages=2)
    observed = author('models').fit_integer(np.array(rows), targets, stages=2)
    groups = {(r['stage'], r['path']): r for r in reference['trace']}
    for node in observed['trace']:
        expected = groups[node['stage'], node['path']]
        members = np.array(expected['membership'], dtype='<i4')
        assert node['count'] == expected['count']
        assert node['residual_sum'] == expected['sum']
        assert node['membership_sha256'] == hashlib.sha256(members.tobytes()).hexdigest()


@pytest.mark.parametrize('before,after,probe', [
    ("side='left'", "side='right'", 'bins'),
    ('numerator*best[3] > best[2]*denominator',
     'numerator*best[3] >= best[2]*denominator', 'fit'),
    ('round_even_ratio(total, 4*count)', 'round_even_ratio(total, 3*count)', 'fit'),
    ('None if depth >= 2', 'None if depth >= 1', 'fit'),
    ('quotient % 2', 'True', 'round'),
])
def test_real_source_mutations_detected(tmp_path, before, after, probe):
    import importlib.util
    source = (KRUGI / 'c107_models.py').read_text()
    assert source.count(before) == 1
    path = tmp_path / 'mutant.py'
    path.write_text(source.replace(before, after))
    spec = importlib.util.spec_from_file_location('c107_fit_mutant', path)
    mutant = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mutant)
    if probe == 'fit':
        rows, targets = xor_train()
        with pytest.raises(AssertionError):
            compare_fit(mutant, rows, targets, stages=2)
    elif probe == 'bins':
        assert mutant.bin_features(np.zeros((1, 8))).tolist() != oracle.bin_features([[0.] * 8])
    else:
        assert mutant.round_even_ratio(1, 2) != oracle.round_even_ratio(1, 2)


def test_teacher_known_answer_full_boundary_context_and_missing_day():
    import c107_independent_teacher as teacher
    raw, calendar, rates = teacher_fixture()
    actual = author('teacher').unit_excess(raw, calendar, rates, 3, 5)
    reference = teacher.unit_excess(raw, calendar, rates, 3, 5)
    assert actual['y_exc'] == pytest.approx(.0037, abs=1e-14)
    assert reference['y_exc'] == pytest.approx(.0037, abs=1e-14)
    assert actual['ticks'] == reference['ticks'] == 370000
    for column in ('net', 'eksp', 'calendar_gap', 'rf_unit', 'rf_cost', 'excess'):
        np.testing.assert_allclose(actual['days'][column], reference['days'][column], atol=1e-14, rtol=0)
    assert reference['days']['eksp'].tolist() == [2/3, 0, 1]
    assert reference['days']['calendar_gap'].tolist() == [3, 1, 2]
    assert actual['label_end'] == reference['label_end']
    # Two independent overlapping counterfactual campaigns never net fees/exposure.
    second = author('teacher').unit_excess(raw, calendar, rates, 4, 6)
    own_second = teacher.unit_excess(raw, calendar, rates, 4, 6)
    assert second['y_exc'] == pytest.approx(own_second['y_exc'], abs=1e-14)
    assert author('teacher').unit_excess(raw, calendar, rates, 3, 5)['ticks'] == actual['ticks']


def test_exact_rational_gain_near_tie_not_binary64():
    magnitude = 10**40
    rows, labels = [], []
    for a, b, y in [(0, 0, -magnitude), (0, 7, 1), (7, 0, 0), (7, 7, magnitude)]:
        rows += [[a, b, 3, 3, 3, 3, 3, 3]] * 100
        labels += [y] * 100
    model = compare_fit(author('models'), rows, labels, stages=2)
    assert model['trees'][0]['feature'] == 1


@pytest.mark.parametrize('relative', [False, True])
def test_primitive_clock_peer_readiness_batch_and_prefix(relative):
    import c107_independent_features as reference
    frames, levels, day = features_fixture()
    module = author('features')
    expected = reference.noon_features(frames, levels, day, relative)
    actual = module.noon_features(frames, levels, day, relative)
    for ticker in frames:
        assert actual[ticker]['ready'] and actual[ticker]['joint_ready']
        assert actual[ticker]['peer_ids'] == expected[ticker]['peer_ids']
        assert list(actual[ticker]['bins']) == expected[ticker]['bins']
        np.testing.assert_array_equal(actual[ticker]['features'], expected[ticker]['features'])
    changed = {t: frame.copy() for t, frame in reversed(list(frames.items()))}
    for frame in changed.values():
        frame.loc[frame['vremya'] >= day + __import__('pandas').Timedelta(hours=12),
                  ['open', 'high', 'low', 'close', 'volume']] = 99999.
    modified = module.noon_features(changed, levels, day, relative)
    for ticker in frames:
        assert list(modified[ticker]['bins']) == list(actual[ticker]['bins'])
        np.testing.assert_array_equal(modified[ticker]['features'], actual[ticker]['features'])
    frames['T16'].loc[11, 'volume'] = 0.
    # Its11:40 positive quote remains a primitive peer for other stocks.
    actual = module.noon_features(frames, levels, day, relative)
    assert not actual['T16']['ready']
    assert actual['T16']['primitive_ready']
    assert 'T16' in actual['T00']['peer_ids']
    assert not actual['T00']['joint_ready']
    frames['T16'].loc[9:11, 'volume'] = 0.
    actual = module.noon_features(frames, levels, day, relative)
    assert 'T16' not in actual['T00']['peer_ids']


def test_teacher_whole_reference_actual_I_P_cash_mapping():
    import pandas as pd
    import c107_independent_teacher as independent
    sys.path.insert(0, str(KRUGI.parents[3] / 'scripts/diap'))
    import c_ispolnenie as I
    import c_pokazateli as P
    raw, calendar, rates = teacher_fixture()
    raw['den'] = raw['vremya'].dt.normalize()
    positions = np.zeros(len(raw))
    positions[3:5] = 1.
    dni = I.v_dni(raw, positions).set_index('den').reindex(calendar, fill_value=0).reset_index()
    dni.rename(columns={'index': 'den'}, inplace=True)
    frames, cash = [], []
    for i in range(17):
        frame = dni.copy()
        if i:
            frame.loc[:, ['net', 'eksp', 'vhody', 'oborot', 'komissiya']] = 0.
        frame['ticker'] = 'T%02d' % i
        frames.append(frame)
        blank = frame.copy()
        blank.loc[:, ['net', 'eksp', 'vhody', 'oborot', 'komissiya']] = 0.
        cash.append(blank)
    symbols = [f'T{i:02d}' for i in range(17)]
    window = (calendar[0], calendar[-1])
    book = P.ryad_portfelya(pd.concat(frames), rates, window, symbols)
    baseline = P.ryad_portfelya(pd.concat(cash), rates, window, symbols)
    result = independent.unit_excess(raw, calendar, rates, 3, 5)
    compared = (book['total'] - baseline['total']) * 17
    np.testing.assert_allclose(compared.loc[result['days']['den']], result['days']['excess'],
                               rtol=0, atol=1e-14)
    assert float(compared.sum()) == pytest.approx(result['y_exc'], abs=1e-14)


@pytest.mark.parametrize('name', ['S5-1', 'S5-2', 'S5-3', 'S6-1', 'S6-2', 'S6-3'])
def test_annual_strict_purge_support_and_independent_fit(name):
    import pandas as pd
    import c107_independent_training as reference
    samples = training_fixture(name)
    observed = author('training').fit_year(samples.iloc[::-1], name, 2015)
    expected = reference.fit_year(samples, name, 2015)
    assert observed['valid'] and expected['valid']
    assert list(observed['selected_ids']) == expected['selected_ids']
    assert observed['model']['f0'] == expected['model']['f0']
    assert observed['model']['trees'] == expected['model']['trees']
    # ExactlyJan1 midnight is unavailable under strict cutoff, no stale-fit fallback.
    samples.loc[0, 'label_end'] = pd.Timestamp('2015-01-01')
    late = author('training').fit_year(samples, name, 2015)
    assert not late['valid'] and late['model'] is None
    assert len(late['selected_ids']) == 999
    assert observed['model']['trees'] == expected['model']['trees']  # immutable old snapshot
    samples.loc[0, 'label_end'] = pd.Timestamp('2014-12-30')
    samples.loc[0, 'x0'] = math.nan
    corrupt = author('training').fit_year(samples, name, 2015)
    assert not corrupt['valid'] and corrupt['model'] is None
    assert len(corrupt['selected_ids']) == 1000  # cannot drop/replace corrupt defined row


def test_class_support_and_future_targets_cannot_change_past_fit():
    import pandas as pd
    samples = training_fixture('S5-2')
    samples['y_exc'] = -.001
    samples.loc[:198, 'y_exc'] = .002
    assert not author('training').fit_year(samples, 'S5-2', 2015)['valid']
    samples.loc[199, 'y_exc'] = .002
    baseline = author('training').fit_year(samples, 'S5-2', 2015)
    assert baseline['valid']
    future = samples.iloc[:20].copy()
    future['sample_id'] = 'future' + future['sample_id']
    future['label_end'] = pd.Timestamp('2015-01-01')
    future['y_exc'] = 1e99
    changed = author('training').fit_year(pd.concat([samples, future]), 'S5-2', 2015)
    assert changed['selected_ids'] == baseline['selected_ids']
    assert changed['model'] == baseline['model']
    from c107_independent_checks import check_fake_year2022_generic_helpers
    check_fake_year2022_generic_helpers()


@pytest.mark.parametrize('name', ['S5-1', 'S5-2', 'S5-3', 'S6-1', 'S6-2', 'S6-3'])
def test_all_six_positive_campaigns_own_nextopen_and_price_exit(name):
    import c107_independent_execution as independent
    frames, opportunities, fits = execution_fixture(name)
    observed = author('execution').execute(frames, opportunities, fits, name)
    reference = independent.execute(frames, opportunities, fits, name)
    for ticker in frames:
        np.testing.assert_array_equal(observed[ticker]['position'], reference[ticker]['position'])
        expected = np.zeros(14)
        if not name.endswith('-3') or ticker in ('T00', 'T01', 'T02'):
            expected[12] = 1.
        np.testing.assert_array_equal(observed[ticker]['position'], expected)
    assert observed['T00']['ledger']['fee'].sum() == .001
    # Executable fill12:00 may have volume0; close event requires positivevolume.
    frames['T00'].loc[12, 'volume'] = 0.
    changed = author('execution').execute(frames, opportunities, fits, name)
    assert changed['T00']['position'][12] == 1.
    assert changed['T00']['position'][13] == 1.


def test_entry_div_latefill_no_2014_inheritance_and_no_package_replacement():
    import pandas as pd
    frames, opportunities, fits = execution_fixture('S5-3')
    day = opportunities['day'].iloc[0]
    banned = author('execution').execute(frames, opportunities, fits, 'S5-3', {'T00': {day}})
    assert banned['T00']['position'].sum() == 0
    assert banned['T01']['position'][12] == 1
    assert banned['T02']['position'][12] == 1
    assert banned['T03']['position'].sum() == 0  # topK rejected member not replaced
    for raw in frames.values():
        raw['vremya'] = raw['vremya'] - pd.DateOffset(years=1)
    opportunities['day'] = opportunities['day'] - pd.DateOffset(years=1)
    opportunities['signal_time'] = opportunities['signal_time'] - pd.DateOffset(years=1)
    opportunities['model_year'] = 2014
    noinherit = author('execution').execute(frames, opportunities, {2014: fits[2015]}, 'S5-3')
    assert all(r['position'].sum() == 0 for r in noinherit.values())


def test_independent_book_and_six_reducers_match_main_contract():
    import pandas as pd
    import c107_independent_book as book
    import c107_independent_metrics as metrics
    sys.path.insert(0, str(KRUGI.parents[3] / 'scripts/diap'))
    import c_ispolnenie as I
    import c_pokazateli as P
    import c_stress as ST
    frames, opportunities, fits = execution_fixture('S5-1')
    positions = {t: np.r_[np.zeros(12), 1., 0.] for t in frames}
    for raw in frames.values():
        raw['den'] = raw['vremya'].dt.normalize()
    day = opportunities['day'].iloc[0]
    market = dict(bary=frames, bumagi=list(frames), stavka=pd.Series(.1, index=[day]))
    own = book.assemble(market, positions)
    observed = pd.concat([I.v_dni(raw, positions[t]).assign(ticker=t)
                          for t, raw in frames.items()], ignore_index=True)
    np.testing.assert_array_equal(own['dni']['net'], observed['net'])
    np.testing.assert_array_equal(own['dni']['eksp'], observed['eksp'])
    main_trades = I.sdelki_iz_pozicij(frames, positions, {t: np.zeros(14, np.int8) for t in frames})
    np.testing.assert_allclose(own['trades']['rezultat'], main_trades['rezultat'], rtol=0, atol=1e-14)
    reduced, count = ST.bez_luchshih_sdelok(observed, main_trades, book.WINDOW, .05)
    assert len(own['best5_selected']) == count
    np.testing.assert_allclose(own['best5_reduced_days']['net'], reduced['net'], rtol=0, atol=1e-14)
    main = P.pokazateli(observed, market['stavka'], book.WINDOW, market['bumagi'])
    check, _ = metrics.basic(observed, market['stavka'], market['bumagi'], book.WINDOW)
    for key in metrics.KEYS:
        np.testing.assert_allclose(check[key], main[key], rtol=0, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize('role', ['author', 'independent'])
def test_production_adapter_eight_callbacks_fourteen_saved_views(tmp_path, role):
    import c107_independent_fixtures as fixtures
    import c107_independent_stage as checker
    module = checker if role == 'independent' else author('stage')
    callbacks = fixtures.lifecycle_callbacks()
    seen = []
    out = tmp_path / role
    def started(name, strategy, record):
        import json
        events = [json.loads(line) for line in (out/'lifecycle.jsonl').read_text().splitlines()]
        assert events[-1]['status'] == 'START'
        assert events[-1]['attempt_id'] == record['attempt_id']
        seen.append(name)
    module.run_stage(out, callbacks, fixtures.lifecycle_provenance(), role=role, on_start=started)
    result = checker.verify(out)
    assert result['callbacks'] == result['attempts'] == 8
    assert result['views'] == result['saved_money_views'] == 14
    assert len(seen) == 8
    with pytest.raises(FileExistsError):
        module.run_stage(out, callbacks, fixtures.lifecycle_provenance(), role=role)
    manifest_path = next(p for p in out.glob('S5-1_*/manifest.json'))
    import json
    manifest = json.loads(manifest_path.read_text())
    table = out/manifest['views']['primary']['artifacts']['model_years']['path']
    import pandas as pd
    frame = pd.read_parquet(table)
    frame.loc[0, 'n'] = 1  # cryptographically resealed, semantically false selected count
    frame.to_parquet(table, index=False)
    fixtures.reseal(out)
    with pytest.raises(ValueError, match='selected count'):
        checker.verify(out)


def test_compact_teacher_matches_full_reference_with_months_gap():
    import pandas as pd
    import c107_independent_teacher as independent
    raw, calendar, rates = teacher_fixture()
    raw.loc[5:, 'vremya'] += pd.Timedelta(days=60)
    calendar = pd.DatetimeIndex(sorted(set(raw['vremya'].dt.normalize()) | {pd.Timestamp('2015-01-03')}))
    rates = pd.Series(.123, index=calendar)
    raw['open'] = 100. + np.arange(len(raw))*.13
    raw['close'] = raw['open']+.17
    full = independent.unit_excess(raw, calendar, rates, 3, 5)
    compact = independent.window_excess(raw, calendar, rates, 3, 5)
    observed = author('teacher').unit_excess(raw, calendar, rates, 3, 5)
    assert full['ticks'] == compact['ticks'] == observed['ticks']
    assert full['y_exc'] == compact['y_exc']
    np.testing.assert_allclose(observed['y_exc'], full['y_exc'], rtol=0, atol=1e-14)
    assert observed['window_start'] == compact['window_start'] == 1
    assert observed['window_end'] == compact['window_end'] == len(raw)


@pytest.mark.parametrize('representation', ['wrong_value', 'float_same_value'])
def test_saved_tree_audit_predicts_without_training_and_detects_leaf_corruption(monkeypatch, representation):
    import copy
    from c107_independent_saved_models import audit_model
    rows, labels = xor_train()
    model = author('models').fit_integer(np.array(rows), labels)
    def forbidden(*args, **kwargs):
        raise AssertionError('saved verification must not fit')
    monkeypatch.setattr(author('models'), 'fit_integer', forbidden)
    monkeypatch.setattr(oracle, 'fit_integer', forbidden)
    audit_model(model, rows, labels)
    corrupt = copy.deepcopy(model)
    leaf = corrupt['trees'][0]['left']['left']
    leaf['leaf'] = float(leaf['leaf']) if representation == 'float_same_value' else leaf['leaf']+1
    with pytest.raises(ValueError, match='leaf|integer'):
        audit_model(corrupt, rows, labels)


@pytest.mark.parametrize('joint', [True, False])
def test_active_entry_year_snapshot_rank_exit_and_missing_joint_cap(joint):
    from c107_independent_fixtures import rank_snapshot_fixture
    import c107_independent_execution as independent
    frames, opportunities, fits = rank_snapshot_fixture(joint)
    expected = independent.execute(frames, opportunities, fits, 'S5-3')
    actual = author('execution').execute(frames, opportunities, fits, 'S5-3')
    for ticker in frames:
        np.testing.assert_array_equal(actual[ticker]['position'], expected[ticker]['position'])
    assert actual['T00']['position'][1] == 1
    assert actual['T00']['position'][4] == (0 if joint else 1)
    assert actual['T00']['position'][-1] == 0
    assert actual['T00']['campaigns'].iloc[0]['model_year'] == 2015


def test_real_past_labels_fit_actions_and_book_through_production_stage(tmp_path):
    from c107_independent_checks import check_positive_production
    check_positive_production(tmp_path)


@pytest.mark.parametrize('kind', ['entry_shift', 'fee', 'v0_exit', 'annual_cutoff',
                                  'calendar_reset', 'future_prefix'])
def test_actual_execution_teacher_purge_and_clock_source_mutants(tmp_path, kind):
    from c107_independent_checks import check_source_mutant
    check_source_mutant(tmp_path, kind)


def test_failed_callback_has_one_durable_terminal_and_no_hidden_retry(tmp_path):
    from c107_independent_checks import check_failed_callback_lifecycle
    check_failed_callback_lifecycle(tmp_path)


def test_resealed_missing_semantic_evidence_is_rejected(tmp_path):
    from c107_independent_checks import check_resealed_semantic_missing
    check_resealed_semantic_missing(tmp_path)


def test_persisted_bool_object_roundtrip_and_original_defect_mutation(tmp_path):
    import pandas as pd
    import c104_artifacts as artifacts
    from c107_independent_checks import mutated
    frame = pd.DataFrame({'ready': pd.Series([True, False, True], dtype=object),
                          'nullable': pd.Series([True, None, False], dtype=object)})
    fixed = author('persistence').persisted(frame)
    record = artifacts.save_table(fixed, tmp_path/'fixed.parquet', tmp_path)
    artifacts.verify_table(tmp_path, record)
    frames, opportunities, fits = execution_fixture('S5-3')
    executed = author('execution').execute(frames, opportunities, fits, 'S5-3')
    campaigns = author('pipeline').execution_tables(executed)['campaigns']
    assert pd.api.types.is_integer_dtype(campaigns['model_year'])
    record = artifacts.save_table(campaigns, tmp_path/'sparse_campaigns.parquet', tmp_path)
    artifacts.verify_table(tmp_path, record)
    mutant = mutated(tmp_path, 'persistence',
        "return series.astype('boolean' if nullable else bool)", 'return series')
    broken = mutant.persisted(frame)
    record = artifacts.save_table(broken, tmp_path/'broken.parquet', tmp_path)
    with pytest.raises(ValueError, match='dtypes mismatch'):
        artifacts.verify_table(tmp_path, record)


def test_independent_histogram_exact_scalar_equivalence_and_full_bound_fit():
    rng = np.random.default_rng(107)
    bins = rng.integers(0, 8, size=(1200, 8)).tolist()
    targets = [int((r[0]-3)*100000+(r[1]>3)*r[2]*20000-r[6]*r[7]*711) for r in bins]
    scalar = oracle.fit_integer(bins, targets)
    hist = oracle.fit_histogram(bins, targets)
    assert scalar['f0'] == hist['f0'] and scalar['trees'] == hist['trees']
    for a, b in zip(scalar['trace'], hist['trace']):
        assert {k: v for k, v in a.items() if k != 'membership'} == b
    large = rng.integers(0, 8, size=(36000, 8))
    targets = [int((int(r[0])-3)*100000+(int(r[1])>3)*int(r[2])*20000) for r in large]
    expected = oracle.fit_histogram(large, targets)
    actual = author('models').fit_integer(large, targets)
    assert expected['f0'] == actual['f0'] and expected['trees'] == actual['trees']
    assert oracle.predict_integer(expected, large[:100]) == list(author('models').predict_integer(actual, large[:100]))


def test_both_cli_guard_before_etl_and_boot_error_is_durable(tmp_path, monkeypatch):
    from c107_independent_checks import check_cli_guard_and_durable_boot_failure
    check_cli_guard_and_durable_boot_failure(tmp_path, monkeypatch)


def test_late_fill_cancel_gap_entry_and_pending_overnight_exit():
    from c107_independent_checks import check_late_gap_and_overnight_execution
    check_late_gap_and_overnight_execution()


def test_source_finish_check_precedes_completed_run_success(tmp_path):
    from c107_independent_checks import check_finish_check_failure
    check_finish_check_failure(tmp_path)
