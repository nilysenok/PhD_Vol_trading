"""Pure/toy IO guard, sequencing, serialization and cross-h aggregation checks."""
import copy
import json
from pathlib import Path
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
import numpy as np
from . import io_guard as guard
from .output import canonical, combine


def fail(call):
    try:
        call()
    except (ValueError, KeyError, FileNotFoundError):
        return
    raise AssertionError('EXPECTED_STOP')


def metadata():
    identity = {str(guard.LOCK): 'io', str(guard.HERE/'CODE_LOCK.json'): 'pure',
                str(guard.DOC/'QUALITY_READ_AUTH.json'): 'same_auth'}
    lock = dict(scope='A1_FIXED_DEEP_DIAGNOSTICS_ONLY', same_quality_auth_sha256='same_auth')
    review = dict(passed=True, preparation_only=True, io_code_lock_sha256='io',
                  pure_code_lock_sha256='pure', same_quality_auth_sha256='same_auth')
    pure = dict(passed=True, preparation_only=True, code_lock_sha256='pure')
    auth = dict(deep_allowed=True, deep_scope='A1_FIXED_DEEP_DIAGNOSTICS_ONLY', deep_pure_code_lock_sha256='pure')
    with patch.object(guard, 'digest', side_effect=lambda p: identity[str(p)]):
        guard.metadata_gate(lock, review, pure, auth)
        for field, value in (('deep_allowed', False), ('deep_scope', 'FINAL'), ('deep_pure_code_lock_sha256', 'other')):
            changed = dict(auth, **{field: value})
            fail(lambda: guard.metadata_gate(lock, review, pure, changed))
        for field, value in (('passed', False), ('preparation_only', False),
                             ('io_code_lock_sha256', 'other'), ('same_quality_auth_sha256', 'other'),
                             ('actual_Y_reads', 1), ('model_fits', 1)):
            changed = dict(review, **{field: value})
            fail(lambda: guard.metadata_gate(lock, changed, pure, auth))
    keys = [f'key{i:02}' for i in range(54)]
    exposure = [dict(key=k, ledger_rows=20, counter_after=226166+20*(i+1)) for i, k in enumerate(keys)]
    receipt = dict(scope='A1_DEV_QUALITY_ONLY', permit={'auth': 'same'}, counter_before=226166,
                   counter_after=227246, ledger_rows=1080, significance_computed=0, final_panels_read=0)
    guard.receipt_gate(receipt, {'auth': 'same'}, exposure, keys)
    fail(lambda: guard.receipt_gate(receipt, {'auth': 'other'}, exposure, keys))
    fail(lambda: guard.receipt_gate(receipt, {'auth': 'same'}, exposure[:-1], keys))
    fail(lambda: guard.receipt_gate(receipt, {'auth': 'same'}, list(reversed(exposure)), keys))


def aggregation():
    encoded = json.loads(canonical(dict(d=np.array(['2016-01-01', 'NaT'], 'datetime64[D]'),
        unknown=np.array([np.nan]), state=np.array([1, 2]), b=np.array([True]))))
    assert encoded['d'] == ['2016-01-01', 'NaT'] and encoded['unknown'][0]['type'] == 'NONFINITE_SOURCE_METADATA'
    result = {}
    for h in (1, 5, 22):
        row = dict(transfer_rows=[], concentration={}, event_records=[dict(branch='full', name='A',
            target_date='2016-02-01', origin='2016-01-04', h=h, gain=.1)])
        result[str(h)] = dict(contrasts={'SK': row})
    summary = combine(result)
    assert len(summary['target_episodes']['SK']) == 1
    assert summary['target_episodes']['SK'][0]['horizons'] == [1, 5, 22]
    assert summary['cross_h_loss_pooled'] is False


def flow():
    from . import runner, io, block
    from .io import checked
    with patch.object(io, 'opaque', return_value='wrong'), patch.object(np, 'load', side_effect=AssertionError('NO_DECODE')):
        fail(lambda: checked(Path('key.npz'), dict(file='key.npz', sha256='expected'), 'key'))
    with patch.object(runner, 'preflight', side_effect=ValueError('CLOSED')):
        fail(lambda: runner.run())
    keys = [f'toy_{i:02}' for i in range(54)]
    records = {k: dict(sha256='toy') for k in keys}
    native = dict(records=[dict(key=k, sha256='toy') for k in keys])
    exposure = {k: dict(labels_sha256='toy', forecasts_sha256={}) for k in keys}
    package = ({'same_quality': 'toy'}, records, records, records, native, exposure)
    fake = dict(contrasts={name: dict(transfer_rows=[], concentration={}, event_records=[])
                         for name in ('SH', 'SK', 'CLJ')})
    calls = []
    def loader(key, *args):
        calls.append(key)
        return {}, {}, np.ones((1, 17)), np.full((1, 17), np.datetime64('2016-01-02'))
    with tempfile.TemporaryDirectory() as directory:
        with patch.object(runner, 'OUT', Path(directory)/'diagnostics'), \
             patch.object(runner, 'preflight', return_value=package), \
             patch.object(io, 'load', side_effect=loader), \
             patch.object(block, 'analyze_block', side_effect=lambda *a: copy.deepcopy(fake)), \
             patch.object(np, 'load', side_effect=AssertionError('NO_SCIENTIFIC_DECODE')):
            with redirect_stdout(StringIO()):
                runner.run(); runner.run(check=True)
            assert calls == sorted(keys)*2
            assert len(list(runner.OUT.iterdir())) == 57
            fail(lambda: runner.run())


def run():
    metadata(); aggregation(); flow()
    return dict(passed=True, actual_source_reads=0, actual_HEAD_reads=0, actual_Y_reads=0,
                actual_loss_reads=0, model_fits=0, new_forecasts=0, source_model_admission=False)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True))
