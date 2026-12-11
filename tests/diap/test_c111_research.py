"""C111 phase1: pure independent scalar references, author bindings and mutants."""
import copy
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, date, timedelta
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import sys
import time
import tracemalloc
import pytest

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'docs/plany/diap/krugi'
sys.path.insert(0, str(BASE))
import c111_models as A
import c111_policy as AP
import c111_clock as AC
import c111_state as AS
import c111_values as AV
import c111_independent_models as O
import c111_independent_policy as OP
import c111_independent_clock as OC
import c111_independent_state as OS
import c111_independent_codec as OD
from c111_independent_cases import rows, toy, TICKERS

CUTOFF = datetime(2015, 1, 1)


def same_model(data, strategy='S5', cutoff=CUTOFF, lam=100):
    author = A.fit_bundle(data, strategy, cutoff, TICKERS, lam)
    own = O.fit(data, strategy, cutoff, TICKERS, lam)
    assert author.status == own.status
    assert author.selected_ids == own.selected_ids
    assert author.n == len(own.papers)
    for group in ((0, 0), (0, 1), (1, 0), (1, 1)):
        if own.status != 'VALID':
            continue
        for ticker in (TICKERS[0], TICKERS[-1], 'NEW'):
            left, right = A.predict(author, ticker, group), O.predict(own, ticker, group)
            assert left.joint == right.states
            assert left.theta == right.excess
            assert sum(p for w, a, p in left.joint) == 1
    return author, own


@pytest.mark.parametrize('lam', [50, 100, 200])
@pytest.mark.parametrize('varied', [False, True])
def test_joint_scalar_exact_priors_sameids_and_return(lam, varied):
    a, o = same_model(rows(varied=varied), lam=lam)
    assert len(a.ticker_cell_buckets) == 68 and len(a.cell_buckets) == 4
    assert sum(b.n for cell, b in a.cell_buckets) == a.n
    assert sum(b.total_y for cell, b in a.cell_buckets) == a.global_bucket.total_y
    assert A.decode_snapshot(json.loads(json.dumps(A.encode_snapshot(a)))) == a
    assert O.decode(json.loads(json.dumps(O.encode(o)))) == o


@pytest.mark.parametrize('n', [0, 1, 999, 1000])
def test_support_exact_raw_rows_and_cold_no_division(n):
    a, o = same_model(rows(n))
    assert a.status == ('VALID' if n >= 1000 else 'COLD')
    if n < 1000:
        with pytest.raises(AV.DataError): A.predict(a, TICKERS[0], (0, 0))
        with pytest.raises(O.DataError): O.predict(o, TICKERS[0], (0, 0))


def test_genuine_pure_bundle_to_all_policy_admissions_and_exact_metadata():
    a, o = same_model(rows(varied=False))
    left = A.predict(a, TICKERS[0], (0, 0))
    right = O.predict(o, TICKERS[0], (0, 0))
    sa, so = AP.score(left, 0, 0, 'S5'), OP.score(right, 0, 0, 'S5')
    assert sa.__dict__ == so.__dict__
    for policy in ('E', 'Q', 'R', 'RETURN', 'B0MATCH'):
        assert AP.admit(sa, policy) and OP.admit(so, policy)
    assert AP.decode_scores(json.loads(json.dumps(AP.encode_scores(sa)))) == sa
    assert OD.unpack_scores(json.loads(json.dumps(OD.pack_scores(so)))) == so


def test_zero_targets_and_surplus_ties_are_valid_not_deleted():
    data = rows(varied=False)
    for row in data:
        row.update(W=0, A=0, Yticks=0)
    a, o = same_model(data)
    assert a.n == 1000 and a.global_bucket.total_y == 0
    score = AP.score(A.predict(a, TICKERS[0], (0, 0)), 0, 0, 'S5')
    assert score.J == score.q == score.R == score.D == score.theta == 0
    assert not any(AP.admit(score, p) for p in ('E', 'Q', 'R', 'RETURN'))
    tied = AP.score(A.Prediction(((1, 2, Fraction(1)),), Fraction(200001)), 1, 2, 'S6')
    assert tied.J == tied.q == tied.D == 0
    assert not AP.admit(tied, 'E') and not AP.admit(tied, 'Q')


@pytest.mark.parametrize('bad', [0, 1, 51, True, 100.])
def test_unregistered_lambda_does_not_create_new_fit_axis(bad):
    with pytest.raises(AV.DataError): A.fit_bundle(rows(1), 'S5', CUTOFF, TICKERS, bad)
    with pytest.raises(O.DataError): O.fit(rows(1), 'S5', CUTOFF, TICKERS, bad)


@pytest.mark.parametrize('law', [((0, 2, Fraction(2)),), ((3, 2, Fraction(1)),),
    ((0, 0, Fraction(1, 2)), (0, 0, Fraction(1, 2)))])
def test_invalid_probability_states_not_clipped_or_renormalized(law):
    with pytest.raises(AV.DataError): AP.score(A.Prediction(law, Fraction(200001)), 0, 0, 'S5')
    with pytest.raises(O.DataError): OP.score(O.Forecast(law, Fraction(200001)), 0, 0, 'S5')


@pytest.mark.parametrize('field,value', [('Yticks', float('nan')), ('Yticks', True),
    ('W', .5), ('W', -1), ('W', 5), ('A', -1), ('A', True), ('cell', (True, 0))])
def test_selected_bad_before_cold_or_valid(field, value):
    data = rows(2)
    data[0][field] = value
    with pytest.raises((AV.DataError, ValueError)): A.fit_bundle(data, 'S5', CUTOFF, TICKERS)
    with pytest.raises((O.DataError, ValueError)): O.fit(data, 'S5', CUTOFF, TICKERS)


def test_future_equal_unclosed_foreign_and_pre2014_targets_untouched():
    data = rows()
    a, o = same_model(data)
    for kind in ('future', 'equal', 'unclosed', 'foreign', 'old'):
        bad = dict(data[0], sample_id='BAD'+kind, Yticks=float('nan'), W=-1)
        if kind == 'future': bad['label_end'] = datetime(2016, 1, 1)
        if kind == 'equal': bad['label_end'] = CUTOFF
        if kind == 'unclosed': bad['label_end'] = None
        if kind == 'foreign': bad['strategy'] = 'S6'
        if kind == 'old': bad['signal_time'] = datetime(2013, 12, 31)
        b, p = same_model(data+[bad])
        assert A.encode_snapshot(a) == A.encode_snapshot(b)
        assert O.encode(o) == O.encode(p)


def test_selected_wholelabel_endpoint_midnight_before_support():
    bad = rows(1)
    bad[0].update(signal_time=datetime(2014, 12, 31, 12), label_end=datetime(2014, 12, 31, 15))
    with pytest.raises(AV.DataError): A.fit_bundle(bad, 'S5', CUTOFF, TICKERS)
    with pytest.raises(O.DataError): O.fit(bad, 'S5', CUTOFF, TICKERS)


def test_future_bad_endpoint_time_is_not_past_selected_validation():
    data = rows()
    later = dict(data[0], sample_id='future-time', label_end=datetime(2016, 1, 1, 15), Yticks=float('nan'))
    a, o = same_model(data+[later])
    assert a.n == len(o.papers) == 1000


@pytest.mark.parametrize('bad_end', [datetime(2014, 12, 31), datetime(2014, 12, 31, 15), 'bad-date'])
@pytest.mark.parametrize('signal', [datetime(2016, 1, 1, 12), CUTOFF])
def test_future_source_availability_excludes_before_corrupt_label_parse(bad_end, signal):
    data = rows()
    baseline = A.fit_bundle(data, 'S5', CUTOFF, TICKERS)
    future = dict(data[0], sample_id='future-source', signal_time=signal,
        label_end=bad_end, W=-1, Yticks=float('nan'))
    changed = A.fit_bundle(data+[future], 'S5', CUTOFF, TICKERS)
    assert A.encode_snapshot(changed) == A.encode_snapshot(baseline)
    assert O.encode(O.fit(data+[future], 'S5', CUTOFF, TICKERS)) == O.encode(O.fit(data, 'S5', CUTOFF, TICKERS))


def test_undefined_exclusion_reason_not_fake_rows_or_targetvalidation():
    data = rows(999)
    undefined = dict(rows(1, start=datetime(2014, 11, 3))[0], sample_id='undefined', defined=False,
        undefined_reason='warmup', W=float('nan'), A=float('nan'), Yticks=float('nan'))
    a, o = same_model(data+[undefined])
    assert a.n == 999 and len(a.exclusions) == len(o.excluded) == 1
    with pytest.raises(AV.DataError):
        A.fit_bundle(data+[dict(undefined, undefined_reason='')], 'S5', CUTOFF, TICKERS)
    with pytest.raises(AV.DataError): A.fit_bundle(data+[data[0]], 'S5', CUTOFF, TICKERS)


def test_actual_cloned_business_source_cannot_inflate_raw_support():
    data = rows(999)
    clone = dict(data[0], sample_id='different-id-same-business-source')
    with pytest.raises(AV.DataError):
        A.fit_bundle(data+[clone], 'S5', CUTOFF, TICKERS)
    with pytest.raises(O.DataError):
        O.fit(data+[clone], 'S5', CUTOFF, TICKERS)


@pytest.mark.parametrize('case', [1, 2, 3, 4])
@pytest.mark.parametrize('strategy', ['S5', 'S6'])
def test_objective_toys_same_distribution_distinct_policies(case, strategy):
    prediction, w, a = toy(case)
    oracle = OP.score(prediction, w, a, strategy)
    result = AP.score(A.Prediction(prediction.states, prediction.excess), w, a, strategy)
    assert result.__dict__ == oracle.__dict__
    expected_j = {1: Fraction(1, 140), 2: Fraction(-1, 70), 3: Fraction(-1, 1100),
                  4: Fraction(83 if strategy == 'S5' else 29, 11000)}[case]
    assert result.J == expected_j
    expected = {1: (True, False, False), 2: (False, True, False),
                3: (False, True, True), 4: (True, False, True)}[case]
    for policy, value in zip(('E', 'Q', 'R'), expected):
        assert AP.admit(result, policy) == OP.admit(oracle, policy) == value


def test_zero_mass_norenorm_q_event_and_abovegoal_not_exactgain():
    prediction = O.Forecast(((0, 0, Fraction(1, 2)), (2, 2, Fraction(1, 2))), Fraction(200001))
    own = OP.score(prediction, 0, 0, 'S6')
    actual = AP.score(A.Prediction(prediction.states, prediction.excess), 0, 0, 'S6')
    assert actual.__dict__ == own.__dict__
    assert actual.R == actual.q == Fraction(1, 2) and actual.J == actual.D == Fraction(1, 2)
    assert not AP.admit(actual, 'Q') and not AP.admit(actual, 'R')
    law = O.Forecast(((2, 2, Fraction(1)),), Fraction(200001))
    s = AP.score(A.Prediction(law.states, law.excess), 9, 10, 'S6')
    assert s.J > 0 and s.D > 0
    mixed = O.Forecast(((1, 2, Fraction(1, 5)), (2, 2, Fraction(4, 5))), Fraction(200001))
    s = AP.score(A.Prediction(mixed.states, mixed.excess), 1, 1, 'S6')
    assert s.J > 0 and s.D < 0


@pytest.mark.parametrize('policy', ['E', 'Q', 'R', 'RETURN', 'B0MATCH'])
def test_strict_return_gate_cold_and_guards_for_all_policies(policy):
    score = AP.score(A.Prediction(((2, 2, Fraction(1)),), Fraction(150000)), 0, 0, 'S5')
    assert AP.admit(score, policy) == (policy == 'B0MATCH')
    assert not AP.admit(score, policy, valid=False)
    assert not AP.admit(score, policy, guards=False)


def test_valid_matched_policy_still_requires_score_metadata():
    with pytest.raises(AV.DataError): AP.admit(None, 'B0MATCH', valid=True)
    with pytest.raises(O.DataError): OP.admit(None, 'B0MATCH', valid=True)
    assert not AP.admit(None, 'B0MATCH', valid=False)
    assert not OP.admit(None, 'B0MATCH', valid=False)


@pytest.mark.parametrize('mutation', ['moment', 'witness', 'status', 'lam', 'fractional', 'extra', 'nfloat'])
def test_actual_model_publisher_crossbinding_mutations_rejected(mutation):
    a = A.fit_bundle(rows(), 'S5', CUTOFF, TICKERS)
    payload = A.encode_snapshot(a)
    if mutation == 'moment': payload['buckets']['global']['total_y'] = '123'
    if mutation == 'witness': payload['selected'][0]['Yticks'] = str(2**300)
    if mutation == 'status': payload['status'] = 'COLD'
    if mutation == 'lam': payload['lam'] = '0100'
    if mutation == 'fractional': payload['selected'][0]['A'] = '2.0'
    if mutation == 'extra': payload['unbound'] = 1
    if mutation == 'nfloat': payload['buckets']['global']['n'] = 1000.
    with pytest.raises(AV.DataError): A.decode_snapshot(payload)


@pytest.mark.parametrize('mutation', ['goal', 'tau', 'q', 'nonreduced', 'extra', 'Jrange', 'Drange', 'identity'])
def test_actual_score_publisher_goal_and_exact_fraction_guards(mutation):
    pred, w, a = toy(1)
    score = AP.score(A.Prediction(pred.states, pred.excess), w, a, 'S6')
    encoded = AP.encode_scores(score)
    if mutation == 'goal': encoded['goal'] = ['1', '10']
    if mutation == 'tau': encoded['tau'] = ['0', '1']
    if mutation == 'q': encoded['q'] = ['2', '1']
    if mutation == 'nonreduced': encoded['J'] = ['2', '280']
    if mutation == 'extra': encoded['OTHER'] = ['0', '1']
    if mutation == 'Jrange': encoded['J'] = ['2', '1']
    if mutation == 'Drange': encoded['D'] = ['2', '1']
    if mutation == 'identity': encoded['D'] = ['0', '1']
    with pytest.raises(AV.DataError): AP.decode_scores(encoded)


def test_immutable_models_hugeintegers_and_sparse_longtails():
    data = rows()
    data[0].update(W=2**75, A=2**80, Yticks=2**250)
    data[1].update(W=0, A=0, Yticks=-2**220)
    a, o = same_model(data)
    encoded = A.encode_snapshot(a)
    assert any(p['Yticks'] == str(2**250) for p in encoded['selected'])
    assert A.decode_snapshot(json.loads(json.dumps(encoded))) == a
    with pytest.raises(FrozenInstanceError): a.status = 'COLD'
    assert O.decode(json.loads(json.dumps(O.encode(o)))) == o


def test_closed_actual_state_independent_policy_dates_availability_and_years():
    a, own = AS.State(), OS.State()
    days = [(date(2014, 12, 31), 0., 0.), (date(2015, 1, 2), 0., .5),
            (date(2015, 1, 5), .01, 1.), (date(2016, 1, 4), -.01, 1.)]
    for day, net, exposure in days:
        available = datetime.combine(day+timedelta(days=1), datetime.min.time())
        a = a.with_day('E', TICKERS[0], day, net, exposure, available)
        own = own.add('E', TICKERS[0], available-timedelta(days=1), net, exposure, available)
    for signal, expected in [(datetime(2015, 1, 2, 12), (0, 0)),
        (datetime(2015, 1, 5, 12), (0, 1)), (datetime(2016, 1, 5, 12), (1, 3))]:
        assert a.counts('E', TICKERS[0], signal) == own.counts('E', TICKERS[0], signal) == expected
        assert a.counts('Q', TICKERS[0], signal) == (0, 0)
        assert a.counts('E', TICKERS[1], signal) == (0, 0)
    assert OD.unpack_state(json.loads(json.dumps(OD.pack_state(own)))) == own


@pytest.mark.parametrize('case', ['early', 'dup', '2014', 'nan', 'exposure', 'bool'])
def test_actual_state_errors_not_partial_or_paperseed(case):
    state = AS.State()
    day, n, e, available = date(2015, 1, 2), 0., 1., datetime(2015, 1, 3)
    if case == 'early': available = datetime(2015, 1, 2, 23, 59)
    if case == '2014': day = date(2014, 12, 31)
    if case == 'nan': n = float('nan')
    if case == 'exposure': e = 2.
    if case == 'bool': n = True
    if case == 'dup': state = state.with_day('E', TICKERS[0], day, n, e, available)
    with pytest.raises(AV.DataError): state.with_day('E', TICKERS[0], day, n, e, available)


def test_same_ticker_date_separate_policy_state_no_aliasing():
    d, at = date(2022, 1, 3), datetime(2022, 1, 4)
    first = AS.State().with_day('E', TICKERS[0], d, .01, 1., at)
    both = first.with_day('Q', TICKERS[0], d, -.01, 1., at)
    assert first.counts('Q', TICKERS[0], at) == (0, 0)
    assert both.counts('E', TICKERS[0], at) == (1, 1)
    assert both.counts('Q', TICKERS[0], at) == (0, 1)


@pytest.mark.parametrize('year', [2015, 2022])
def test_clock_clean_jan_cold_single_july_lazy_generator_and_strict_cutoffs(year):
    data = rows(999)+rows(10, start=datetime(year, 3, 1))
    equal = dict(rows(1)[0], sample_id='equal', label_end=datetime(year, 7, 1), Yticks=float('nan'))
    data += [equal]
    a, result = AC.Clock().advance(iter(data), 'S5', datetime(year, 8, 1), TICKERS)
    own, expected = OC.Clock().advance(iter(data), 'S5', datetime(year, 8, 1), TICKERS)
    assert result.status == expected.status == 'VALID'
    assert [r.cutoff for r in a.requests] == [datetime(year, 1, 1), datetime(year, 7, 1)]
    assert result.snapshot.n == len(expected.snapshot.papers) == 1009
    b, later = a.advance(rows(1), 'S5', datetime(year, 12, 31), TICKERS)
    assert b.requests == a.requests and later.snapshot is result.snapshot
    assert own.requests[-1].snapshot.selected_ids == result.snapshot.selected_ids


def test_clock_jan_valid_no_july_even_changed_future_or_past_input():
    a, first = AC.Clock().advance(rows(), 'S5', datetime(2022, 1, 2), TICKERS)
    changed = rows()
    changed[0]['Yticks'] = float('nan')
    b, second = a.advance(changed, 'S5', datetime(2022, 9, 1), TICKERS)
    assert len(b.requests) == 1 and second.snapshot is first.snapshot
    assert len(a.requests) == 1
    with pytest.raises(AV.DataError):
        a.advance(rows(), 'S5', datetime(2022, 9, 1), TICKERS[::-1])


def test_clock_july_cold_never_retries_and_next_year_is_new_snapshot():
    clock, first = AC.Clock().advance(rows(999), 'S5', datetime(2022, 7, 1), TICKERS)
    again, second = clock.advance(rows(), 'S5', datetime(2022, 10, 1), TICKERS)
    assert first.status == second.status == 'COLD' and len(again.requests) == 2
    final, third = again.advance(rows(), 'S5', datetime(2023, 1, 1), TICKERS)
    assert third.status == 'VALID' and len(final.requests) == 3


def test_clock_selected_bad_is_error_before_support_and_never_rescued():
    bad = rows(1)
    bad[0]['Yticks'] = float('nan')
    with pytest.raises(AC.ClockFailure) as failure:
        AC.Clock().advance(bad, 'S5', datetime(2022, 8, 1), TICKERS)
    state = failure.value.clock
    assert failure.value.result.status == 'ERROR' and len(state.requests) == 1
    assert state.requests[0].cutoff == datetime(2022, 1, 1)
    with pytest.raises(AC.ClockFailure) as repeated:
        state.advance(rows(), 'S5', datetime(2022, 12, 1), TICKERS)
    assert repeated.value.clock.requests == state.requests
    with pytest.raises(OC.ClockFailure) as own:
        OC.Clock().advance(bad, 'S5', datetime(2022, 8, 1), TICKERS)
    assert len(own.value.clock.requests) == 1 and own.value.result.status == 'ERROR'


def test_actual_minimum_mutant_rejected_by_scalar_oracle(monkeypatch):
    monkeypatch.setattr(A, 'MINIMUM', 999)
    with pytest.raises(AssertionError): same_model(rows(999))


def copied_module(tmp_path, module, replacements):
    path = Path(module.__file__)
    source = path.read_text()
    for old, new in replacements:
        assert old in source
        source = source.replace(old, new)
    name = 'mutant_'+path.stem
    location = tmp_path/(name+'.py')
    location.write_text(source)
    spec = importlib.util.spec_from_file_location(name, location)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def test_actual_surplus_vs_postratio_sourcecopy_mutant_caught(tmp_path):
    mutant = copied_module(tmp_path, AP, [('surplus = w - tau * a', 'surplus = wi+w-tau*(ai+a)')])
    prediction = A.Prediction(((0, 2, Fraction(1)),), Fraction(200001))
    expected = OP.score(O.Forecast(prediction.joint, prediction.theta), 9, 10, 'S6')
    wrong = mutant.score(prediction, 9, 10, 'S6')
    with pytest.raises(AssertionError): assert wrong.__dict__ == expected.__dict__


def test_actual_future_publication_state_mutant_caught(tmp_path):
    mutant = copied_module(tmp_path, AS, [(' or record.available_at > signal', '')])
    correct, wrong = AS.State(), mutant.State()
    d, available = date(2022, 1, 1), datetime(2022, 1, 10)
    correct = correct.with_day('E', TICKERS[0], d, .01, 1., available)
    wrong = wrong.with_day('E', TICKERS[0], d, .01, 1., available)
    assert correct.counts('E', TICKERS[0], datetime(2022, 1, 5)) == (0, 0)
    with pytest.raises(AssertionError):
        assert wrong.counts('E', TICKERS[0], datetime(2022, 1, 5)) == (0, 0)


def test_pure_toy_feasibility_many_A_exact_large_denominators(capsys):
    data = rows()
    for i, row in enumerate(data):
        row.update(W=i % 5, A=i+5, Yticks=2**150+i)
    tracemalloc.start()
    began = time.perf_counter()
    a = A.fit_bundle(data, 'S5', CUTOFF, TICKERS)
    prediction = A.predict(a, 'NEW', (0, 0))
    scored = AP.score(prediction, 23, 71, 'S6')
    elapsed = time.perf_counter()-began
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(prediction.joint) == 1000 and sum(p for w, aa, p in prediction.joint) == 1
    assert scored.J.denominator > 2**63
    assert AP.decode_scores(json.loads(json.dumps(AP.encode_scores(scored)))) == scored
    with capsys.disabled():
        print(json.dumps({'scope': 'pure_generated_toy_only', 'rows': 1000,
            'distinct_A': 1000, 'seconds': elapsed, 'tracemalloc_peak_bytes': peak,
            'J_denominator_bits': scored.J.denominator.bit_length()}, sort_keys=True))


@pytest.mark.parametrize('bad', ['2022-01-01T00:00:00.0000001', '2022-01-01T00:00:00+03:00'])
def test_timestamp_metadata_never_silently_truncates_or_uses_timezone(bad):
    with pytest.raises(AV.DataError): AV.timestamp(bad)


def test_phase1_source_scope_has_no_wip_or_numeric_libraries():
    import ast
    files = sorted(BASE.glob('c111_*.py'))
    forbidden = ('c110', 'numpy', 'pandas', 'numba', 'pyarrow', 'c109')
    for path in files:
        if 'independent' not in path.name and path.stem not in (
                'c111_values', 'c111_models', 'c111_codec', 'c111_policy', 'c111_state', 'c111_clock'):
            continue
        tree = ast.parse(path.read_text())
        assert len(path.read_text().splitlines()) <= 500
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef): assert node.end_lineno-node.lineno+1 <= 60
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) else [])
            assert not any(n and n.startswith(forbidden) for n in names)
            if 'independent' in path.name and path.stem not in ('c111_independent_proof',):
                assert not any(n in ('c111_models', 'c111_policy', 'c111_state', 'c111_clock') for n in names)
