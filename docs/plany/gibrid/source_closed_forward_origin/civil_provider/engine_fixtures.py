"""Synthetic engine acceptance. All values are invented integers; no project imports."""
from dataclasses import replace
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from engine_ledger import H, MOSCOW, IssueLedger, Request, Stop, canonical, morning, utc
from engine_provider import BarReceipt, CivilProvider
from engine_teachers import TargetReceipt, TeacherMaterializer

NAMES = tuple('name%02d' % i for i in range(17))
START, END, CUT = date(2021, 3, 27), date(2021, 4, 1), datetime(2021, 4, 1, 0, tzinfo=MOSCOW)
CLOCK = sha256(b'SYNTHETIC_SESSION_CLOCK_ONLY_NOT_ADMISSION').hexdigest()
HASHES = {key: sha256(key.encode()).hexdigest() for key in ('feature', 'state', 'source', 'parameter')}


def stop(fn, expected):
    try:
        fn()
    except Stop as exc:
        assert str(exc) == expected, (str(exc), expected)
    else:
        raise AssertionError('missing ' + expected)


def pool(change_future=False):
    rows = []
    for number in range(50):
        d = date(2021, 3, 1) + timedelta(days=number)
        if d.weekday() > 4:
            continue
        for i, name in enumerate(NAMES):
            if i == 16 and d == date(2021, 3, 29):
                continue
            value = float((i + 1) * (number + 1))
            if change_future and d >= date(2021, 3, 29):
                value *= 10
            body = sha256(canonical((str(d), name, value))).hexdigest()
            rows.append(BarReceipt(d, name, value, 'fixture-v1', body,
                datetime(d.year, d.month, d.day, 18, tzinfo=MOSCOW)))
    return tuple(rows)


def run(change_future=False, native_only=False, last=END):
    source = pool(change_future)
    provider = CivilProvider('full', NAMES, START, END)
    old_day = None
    d = START
    while d <= last:
        arrivals = [r for r in source if utc(r.available_from) < utc(morning(d))
                    and (old_day is None or utc(r.available_from) >= utc(morning(old_day)))]
        requests = provider.open_day(d, arrivals)
        prefix = provider.view(d)
        snapshot = sha256(canonical([r.body_sha256 for r in prefix])).hexdigest()
        for request in requests:
            native_day = any(r.day == d for r in source)
            if native_only and not native_day:
                provider.seal(request, None, HASHES, status='STOP_SYNTHETIC_NON_NATIVE_REQUEST')
            else:
                # Invented positive denominator is stored now, not recomputed at fit.
                denominator = 1.0 + sum(r.value for r in prefix if r.name == request.name)
                hashes = dict(HASHES, feature=snapshot, state=snapshot)
                provider.seal(request, denominator, hashes)
        old_day, d = d, d + timedelta(days=1)
    return provider, source


def packets(provider, source):
    result = []
    known = provider.snapshot_receipts()
    for issue in provider.ledger.entries().values():
        request = issue.request
        if issue.status != 'OK' or (request.origin, request.name) not in known:
            continue
        future = [r for r in source if r.name == request.name and r.day > request.origin]
        if len(future) < request.h:
            continue
        target = future[request.h - 1]
        if utc(target.available_from) < utc(CUT):
            result.append(TargetReceipt(request, target.day, target.body_sha256, CLOCK, target.available_from))
    return result


def check():
    native, source = run(native_only=True)
    civil, _ = run()
    native_keys = [key for key, issue in native.ledger.entries().items() if issue.status == 'OK']
    assert all(native.ledger.entries()[key] == civil.ledger.entries()[key] for key in native_keys)
    assert len(civil.ledger.entries()) == 6 * 17 * 3
    clock = {CLOCK: {(p.request.key, p.target_day.isoformat()) for p in packets(civil, source)}}
    a, b = TeacherMaterializer(native, clock), TeacherMaterializer(civil, clock)
    assert a.close((2021, 1), CUT, packets(native, source)) == b.close((2021, 1), CUT, packets(civil, source))
    assert a.rows() and a.weights(1) == b.weights(1)
    # UNKNOWN does not train; personal missing origin has no teacher even with a future target.
    assert not any(row.key[1] == '2021-03-29' and row.key[2] == NAMES[-1] for row in b.rows())
    assert not any(row.key[1] in ('2021-03-27', '2021-03-28') for row in b.rows())
    # Fixed17 normalization is separate for each horizon and excludes n_i=0 division.
    weights = dict(b.weights(1))
    for name in NAMES:
        total = sum(w for key, w in weights.items() if key[2] == name)
        assert abs(total - 1 / 17) < 1.e-14
    old, _ = run(last=date(2021, 3, 29))
    changed, _ = run(change_future=True, last=date(2021, 3, 29))
    assert old.ledger.digest() == changed.ledger.digest()
    # No receipt at exact 09:00 is known, and naive clocks never silently localize.
    sample = source[0]
    isolated = lambda: CivilProvider('full', NAMES, START, END)
    stop(lambda: isolated().open_day(START, [replace(sample, available_from=morning(START))]), 'STOP_RECEIPT_NOT_AVAILABLE')
    stop(lambda: isolated().open_day(START, [replace(sample, available_from=datetime(2021, 3, 1))]), 'STOP_NAIVE_CLOCK')
    stop(lambda: isolated().open_day(START, [replace(sample, day=START)]), 'STOP_CURRENT_OR_FUTURE_BAR')
    config = isolated()
    config._config = ('T2019', NAMES, START, END)
    stop(lambda: config.open_day(START), 'STOP_PROVIDER_CONFIG_MUTATION')
    provider = isolated()
    provider.open_day(START, [sample, sample])
    assert len(provider.view(START)) == 1
    stop(lambda: provider._accept(replace(sample, version='fixture-v2'), START), 'STOP_RECEIPT_REVISION')
    stop(lambda: provider._accept(replace(sample, body_sha256=sha256(b'new').hexdigest()), START), 'STOP_RECEIPT_REVISION')
    newer = replace(sample, day=date(2021, 3, 3))
    later = isolated(); later.open_day(START, [newer])
    stop(lambda: later._accept(sample, START), 'STOP_LATE_BAR_INSERTION')
    ledger = IssueLedger(); request = Request('full', START, NAMES[0], 1)
    issue = ledger.record(request, 2.0, HASHES)
    assert ledger.record(request, 2.0, HASHES) == issue
    stop(lambda: ledger.record(request, 3.0, HASHES), 'STOP_DENOMINATOR_OR_ISSUE_REWRITE')
    stop(lambda: ledger.record(request, 2.0, HASHES, issued_at=morning(START)+timedelta(hours=1)), 'STOP_NOT_REGISTERED_MORNING')
    # Caller mutation cannot rewrite the actual byte ledger.
    external = ledger.get(request)
    object.__setattr__(external, 'denominator_hex', float(77).hex())
    assert ledger.get(request).denominator == 2.0
    # Frozen objects, copied immutable entries and independent seal detect a private tamper.
    ledger._data[request.key] = canonical({'illegal': 'replacement'})
    stop(ledger.verify, 'STOP_ISSUE_LEDGER_MUTATION')
    assert utc(morning(START)).hour == 6
    assert utc(morning(START)) == datetime(2021, 3, 27, 6, tzinfo=timezone.utc)
    # No completeness inference from observed bars: absent clock proof must STOP.
    missing_clock = TeacherMaterializer(deepcopy(civil))
    stop(lambda: missing_clock.close((2021, 1), CUT, packets(civil, source)), 'STOP_UNPROVED_TARGET_SESSION_CLOCK')
    wrong = TeacherMaterializer(deepcopy(civil), clock)
    changed_label = replace(packets(civil, source)[0], target_day=date(2021, 3, 31))
    if changed_label != packets(civil, source)[0]:
        stop(lambda: wrong.close((2021, 1), CUT, [changed_label]), 'STOP_TARGET_HORIZON_CLOCK_BINDING')
    # A provider STOP is absorbing before any next issue, with old ledger bytes unchanged.
    failed = deepcopy(old)
    before = failed.ledger.digest()
    existing = failed.receipt(date(2021, 3, 1), NAMES[0])
    stop(lambda: failed.open_day(date(2021, 3, 30), [replace(existing, version='v2')]), 'STOP_RECEIPT_REVISION')
    assert failed.ledger.digest() == before
    stop(lambda: failed.view(date(2021, 3, 29)), 'STOP_RECEIPT_REVISION')
    # Quarter close is irreversible; missing packets never become new old teachers later.
    empty = TeacherMaterializer(civil, clock); empty.close((2021, 1), CUT, [])
    stop(lambda: empty.close((2021, 1), CUT, packets(civil, source)), 'STOP_DUPLICATE_OR_REWOUND_QUARTER')
    from engine_regressions import check as regression_check
    regression_flags = regression_check()
    return dict(passed=True, synthetic_only=True, civil_requests=306, **regression_flags,
        immutable_issue_denominator=True, immutable_version_hash=True,
        positive_origin_only=True, unknown_not_absent=True, native_bank_parity=True,
        future_perturbation_invariance=True, fixed17_per_h_weights=True,
        timezone_and_strict_clock=True, current_future_late_revision_stop=True,
        target_session_clock_not_inferred=True, no_model_or_market_imports=True,
        historical_values_read=0, final_read_allowed=False, dev_adapter_allowed=False)


if __name__ == '__main__':
    result = check()
    assert result == json.loads(Path(__file__).with_name('ENGINE_RESULT.json').read_text())
    print('PASS: PURE provider ledger/receipts/teachers/clocks; no market/model imports')
