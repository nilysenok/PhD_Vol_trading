"""Boundary regressions on invented receipts; no source/model readers."""
from dataclasses import replace
from datetime import date
from unittest.mock import patch
from engine_ledger import IssueLedger
from engine_provider import CivilProvider
from engine_teachers import TeacherMaterializer


def check():
    import engine_fixtures as f
    p = CivilProvider('full', f.NAMES, f.START, f.END)
    sample = f.pool()[0]
    p.open_day(f.START, (row for row in [sample]))
    assert len(p.snapshot_receipts()) == 1
    for value in (0., -.25):
        p = CivilProvider('full', f.NAMES, f.START, f.END)
        p.open_day(f.START, [replace(sample, value=value)])
        assert p.present(sample.day, sample.name, f.CUT)
        assert p.receipt(sample.day, sample.name).value == value
    original_record, original_pool = IssueLedger.record, f.pool
    for mode in ('overflow', 'underflow'):
        def denominator(self, request, value, hashes, ready=True, status='OK', issued_at=None):
            selected = status == 'OK' and request.origin == date(2021, 3, 29)
            if selected and request.name == f.NAMES[0] and request.h == 1:
                value = 1.e-320 if mode == 'overflow' else 1.e308
            return original_record(self, request, value, hashes, ready, status, issued_at)
        def payload(*args, **kwargs):
            rows = original_pool(*args, **kwargs)
            return tuple(replace(row, value=1.e-320) for row in rows) if mode == 'underflow' else rows
        with patch.object(IssueLedger, 'record', denominator), patch.object(f, 'pool', payload):
            provider, source = f.run()
        packets = f.packets(provider, source)
        clock = {f.CLOCK: {(p.request.key, p.target_day.isoformat()) for p in packets}}
        teacher = TeacherMaterializer(provider, clock)
        f.stop(lambda: teacher.close((2021, 1), f.CUT, packets),
               'STOP_NONFINITE_OR_NONPOSITIVE_TEACHER_RATIO')
        f.stop(provider.snapshot_receipts, 'STOP_NONFINITE_OR_NONPOSITIVE_TEACHER_RATIO')
        assert not teacher._rows  # No partial append before failure.
    with patch.object(f, 'pool', lambda *args, **kwargs:
                      tuple(replace(row, value=0.) for row in original_pool(*args, **kwargs))):
        provider, source = f.run()
    packets = f.packets(provider, source)
    clock = {f.CLOCK: {(p.request.key, p.target_day.isoformat()) for p in packets}}
    assert not TeacherMaterializer(provider, clock).close((2021, 1), f.CUT, packets)
    assert provider.receipt(sample.day, sample.name) is not None
    return dict(generator_arrivals_preserved=True, payload_sign_not_presence=True,
                zero_target_known_not_trained=True, ratio_overflow_absorbing_stop=True,
                ratio_underflow_absorbing_stop=True)
