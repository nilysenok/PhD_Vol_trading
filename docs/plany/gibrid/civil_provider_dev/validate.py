"""DEV oracle is used only here, after the primary manifest exists and purpose guard."""
from hashlib import sha256
import json
from guard import DOC, ROOT, require, expected_keys


def forecast_errors(np, actual, reference):
    if actual.shape != reference.shape or not (np.isfinite(actual) & np.isfinite(reference)).all():
        raise ValueError('forecast shape/finite parity')
    if not ((actual > 0) & (reference > 0)).all():
        raise ValueError('forecast positive parity')
    error = np.abs(actual - reference)
    absolute = float(np.max(error, initial=0.))
    relative = float(np.max(error / np.abs(reference), initial=0.))
    if absolute > 1.e-11 or relative > 1.e-11:
        raise ValueError('forecast requires separate absolute AND relative bounds')
    return absolute, relative


def validate(permit):
    require(permit)
    import numpy as np
    # These are the only oracle paths. Never passed to the primary adapter.
    oracle = ROOT / 'docs/plany/gibrid/own_lj_dev/data'
    primary = DOC / 'data'
    lock = json.loads((DOC / 'SOURCE_CODE_LOCK.json').read_text())
    if sha256((oracle / 'manifest.json').read_bytes()).hexdigest() != lock['oracle_manifest_validator_only_sha256']:
        raise ValueError('signed DEV oracle manifest changed')
    left = json.loads((primary / 'manifest.json').read_text())
    right = json.loads((oracle / 'manifest.json').read_text())
    keys = {row['key'] for row in left['records']}
    if keys != expected_keys() or {row['key'] for row in right['records']} != expected_keys():
        raise ValueError('exact matching DEV54 oracle domain required')
    comparisons, scalars, bitwise, maximum, max_relative = 0, 0, 0, 0., 0.
    features, states, teachers = 0, 0, 0
    for key in sorted(keys):
        lp, rp = primary / (key + '.npz'), oracle / (key + '.npz')
        lrow = next(row for row in left['records'] if row['key'] == key)
        rrow = next(row for row in right['records'] if row['key'] == key)
        if sha256(lp.read_bytes()).hexdigest() != lrow['sha256'] or sha256(rp.read_bytes()).hexdigest() != rrow['sha256']:
            raise ValueError('DEV output/oracle artifact hash changed')
        with np.load(lp, allow_pickle=False) as a, np.load(rp, allow_pickle=False) as b:
            for name in ('names', 's', 'cut', 'end', 'h'):
                np.testing.assert_array_equal(a[name], b[name])
            for name in ('B', 'XP', 'T0', 'L_J'):
                absolute, relative = forecast_errors(np, a[name], b[name])
                max_relative = max(max_relative, relative)
                scalars += a[name].size; comparisons += 1
                bitwise += int(a[name].dtype == b[name].dtype and a[name].tobytes() == b[name].tobytes())
                maximum = max(maximum, float(np.max(np.abs(a[name]-b[name]), initial=0.)))
            for name in ('O', 'R', 'z16', 'z19', 'ready16', 'ready19', 'mask16', 'mask19'):
                if a[name].dtype.kind in 'fc':
                    np.testing.assert_allclose(a[name], b[name], atol=1.e-11, rtol=1.e-11, equal_nan=True)
                else:
                    np.testing.assert_array_equal(a[name], b[name])
                features += 1
            for name in ('bank16_s', 'bank16_v', 'bank16_i', 'bank19_s', 'bank19_v', 'bank19_i',
                         'bank16_sourceblock', 'bank19_sourceblock'):
                np.testing.assert_array_equal(a[name], b[name]); teachers += 1
            for name in ('bank16_z', 'bank16_rho', 'bank19_z', 'bank19_rho',
                         'bank16_denominator', 'bank19_denominator', 'state_parameters'):
                np.testing.assert_allclose(a[name], b[name], atol=1.e-11, rtol=1.e-11)
            for name in sorted(set(a.files) & set(b.files)):
                if name.startswith(('fit16_', 'fit19_')):
                    if a[name].dtype.kind in 'fc':
                        np.testing.assert_allclose(a[name], b[name], atol=1.e-11, rtol=1.e-11)
                    else:
                        np.testing.assert_array_equal(a[name], b[name])
            ids = b['bank19_i']; count = np.bincount(ids, minlength=17)
            np.testing.assert_array_equal(a['bank19_weight'], 1. / (17 * count[ids]) if len(ids) else np.empty(0))
            for i in range(17):
                dates, path = b[f'state_dates_{i}'], b[f'state_path_{i}']
                expected = path[:, dates.searchsorted(a['s'])].T
                np.testing.assert_allclose(a['state_at_query'][:, :, i], expected, atol=1.e-11, rtol=1.e-11)
                states += 1
    if comparisons != 216 or scalars != 308040:
        raise ValueError('DEV216/308040 domain mismatch')
    output = dict(passed=True, scope='CIVIL_DEV_PARITY_ONLY', matrices=comparisons,
        scalars=scalars, bitwise_matrices=bitwise, max_abs=maximum, max_relative=max_relative,
        feature_checks=features, state_checks=states, teacher_key_checks=teachers,
        metrics_computed=0, historical_ingestion_evidence=False,
        availability_kind='SIMULATED_REPLAY_CONTRACT', final_read=False)
    target = DOC / 'DEV_PARITY.json'
    if target.exists():
        if json.loads(target.read_text()) != output:
            raise ValueError('changed parity result; refuse overwrite')
    else:
        target.write_text(json.dumps(output, indent=2, sort_keys=True) + '\n')
    print('PASS DEV54/216/308040 parity; no quality metrics or historical-ingestion claim')
