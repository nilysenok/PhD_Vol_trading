"""Pure civil-provider invariance contracts. Synthetic integers, no market reader/model."""
from bisect import bisect_right
import hashlib
import json
from pathlib import Path

NAMES = tuple('name%02d' % i for i in range(17))
H = (1, 5, 22)


def civil_days(start, stop):
    return tuple(range(start, stop))


def visible(records, morning):
    return tuple(row for row in records if row[2] < morning and row[0] < int(morning))


def snapshot(records, day):
    past = visible(records, day + .375)
    return tuple((name, tuple((d, value) for d, who, at, value in past if who == name))
                 for name in NAMES)


def labels(records, origin, name, h):
    dates = sorted(d for d, who, at, value in records if who == name)
    index = bisect_right(dates, origin) + h - 1
    return dates[index] if index < len(dates) else None


def bank(records, requests, cut):
    rows = []
    for origin in requests:
        for name in NAMES:
            # PRESENT is based on the original bar receipt, never its future Y.
            receipt = next((r for r in records if r[0] == origin and r[1] == name), None)
            if receipt is None or receipt[2] >= cut:
                continue
            for h in H:
                target = labels(records, origin, name, h)
                if target is not None and target < int(cut):
                    target_receipt = next(r for r in records if r[0] == target and r[1] == name)
                    if target_receipt[2] < cut:
                        # Immutable issued-state digest stands for a teacher denominator ID.
                        issued = hashlib.sha256(repr(snapshot(records, origin)).encode()).hexdigest()
                        rows.append((origin, name, h, target, issued))
    return tuple(rows)


def consume(state, row):
    day, name, available, value = row
    key = (day, name)
    if key in state:
        if state[key] != value:
            raise ValueError('STOP_REVISION')
        return
    prior = [d for d, who in state if who == name]
    if prior and day < max(prior):
        raise ValueError('STOP_LATE_INSERTION')
    state[key] = value


def check():
    sessions = tuple(d for d in range(90) if (d % 7 < 5 and d != 17) or d == 27)
    records = tuple((d, name, d + .75, (i + 1) * (d + 1))
                    for d in sessions for i, name in enumerate(NAMES)
                    if not (name == NAMES[-1] and d == 9))
    native = tuple(sorted(set(r[0] for r in records)))
    civil = civil_days(0, 90)
    assert len(civil) == 90 and len(NAMES) == 17
    assert set(native) < set(civil)
    # Stateful replay only consumes new receipts, not requests.
    def replay(requests):
        seen = set()
        state = []
        output = {}
        for d in requests:
            for row in visible(records, d + .375):
                if (row[0], row[1]) not in seen:
                    seen.add((row[0], row[1])); state.append(row)
            output[d] = tuple(state)
        return output
    old, extended = replay(native), replay(civil)
    assert all(old[d] == extended[d] for d in native)
    assert bank(records, native, 80.375) == bank(records, civil, 80.375)
    # Target remains h sessions strictly after d; no h shift on an observed origin.
    for d in native:
        for name in NAMES:
            dates = [r[0] for r in records if r[1] == name]
            if d in dates:
                j = dates.index(d)
                for h in H:
                    old_target = dates[j + h] if j + h < len(dates) else None
                    assert old_target == labels(records, d, name, h)
    # Future-value perturbation does not affect a current issue/status PRESENT.
    changed = tuple((d, name, at, value * 1000 if d >= 30 else value)
                    for d, name, at, value in records)
    assert snapshot(records, 30) == snapshot(changed, 30)
    assert len(bank(records, native, 80.375)) == len(bank(changed, civil, 80.375))
    # Late past receipt breaks old-prefix equality: obligation, not a harmless calendar fix.
    late = tuple((d, name, 40.75 if d == 10 else at, value)
                 for d, name, at, value in records)
    assert snapshot(records, 12) != snapshot(late, 12)
    state = {}
    consume(state, (3, NAMES[0], 3.75, 4))
    consume(state, (3, NAMES[0], 3.75, 4))
    assert len(state) == 1
    for bad, reason in (((3, NAMES[0], 4.75, 99), 'STOP_REVISION'),
                        ((2, NAMES[0], 4.75, 3), 'STOP_LATE_INSERTION')):
        try:
            consume(state, bad)
        except ValueError as exc:
            assert str(exc) == reason
        else:
            raise AssertionError('late/revision event accepted')
    # Bad old kernel using current RV cannot be re-labelled a morning feature.
    current = tuple(r for r in records if r[0] == 10)
    assert current and not any(r in visible(records, 10.375) for r in current)
    return dict(passed=True, synthetic_only=True, civil_days=90, names=17,
                native_days=len(native), extra_civil_days=len(civil)-len(native),
                equal_receipt_states_on_native=True, equal_teacher_bank=True,
                unchanged_native_h_targets=True, current_bar_unavailable=True,
                late_delivery_detected=True, duplicate_noop=True, revision_and_late_insertion_stop=True,
                historical_market_values_read=0)


if __name__ == '__main__':
    result = check()
    expected = Path(__file__).with_name('PURE_RESULT.json')
    assert result == json.loads(expected.read_text())
    print('PASS: civil-grid receipt/state/teacher/target invariance; synthetic only')
