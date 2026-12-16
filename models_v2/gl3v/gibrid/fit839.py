"""K842 gated historical fit/issue only. No current targets or quality reader."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .input839 import ROOT, REPO, guard

INPUT, DIR = ROOT / 'early_839_inputs', ROOT / 'early_839'
REVIEW = ROOT / 'review_839/input_validation.json'


def preflight():
    provenance = guard(caller=__file__)
    from .input837 import frozen, sha
    from .screen837 import native_paths
    for module in ('screen839.py', 'fitcore839.py'):
        frozen(REPO / 'models_v2/gl3v/gibrid' / module)
    for name in ('manifest.json', 'precontrol_gate.csv', 'precontrol_blocks.csv',
                 'precontrol_personal.csv', 'verdict.json'):
        frozen(INPUT / name)
    frozen(REVIEW)
    independent = json.loads(REVIEW.read_text())
    assert independent['passed'] and independent['files'] == 54 and independent['personal'] == 918
    for key in ('arrays_passed', 'masks_passed', 'D_passed', 'centers_passed', 'rank_spectra_passed', 'C_descriptor_only', 'source_join',
                'raw_past_pathreason', 'raw_hclock', 'global_potential_passed'):
        assert independent[key] is True
    for key in ('response_arrays_read', 'coefficients_read', 'fit', 'currentY', 'C_forecasts_decoded'):
        assert independent[key] is False
    verdict = json.loads((INPUT / 'verdict.json').read_text())
    assert verdict['global_potential_passed'] is True and verdict['technical_failure'] is False
    assert verdict['next_phase'] == 'WAIT_INDEPENDENT_AND_SEPARATE_FIT_FREEZE'
    assert all(verdict[k] is False for k in ('response_arrays_read', 'coefficients_read', 'fit', 'currentY'))
    gates = pd.read_csv(INPUT / 'precontrol_gate.csv')
    assert len(gates) == 6 and gates.potential.eq(1).all() and gates.outer.eq(1).all()
    assert set(zip(gates.branch, gates.h)) == {(tag, h) for tag in ('full', 'T2019') for h in (1, 5, 22)}
    assert len(independent['potential_gates']) == 6 and all(row['potential'] for row in independent['potential_gates'])
    columns = ('branch', 'h', 'quarters', 'total_quarters', 'outer', 'potential')
    assert {tuple(row[k] for k in columns) for row in independent['potential_gates']} == {tuple(row[k] for k in columns) for row in gates.to_dict('records')}
    paths = native_paths(INPUT)
    expected = {p.name for p in paths}
    for directory, artifacts in ((INPUT, independent['artifacts']),
            (ROOT / 'early_838', json.loads((ROOT / 'review_838/fit_validation.json').read_text())['artifacts'])):
        assert {p.name for p in native_paths(directory)} == expected
        assert len(artifacts) == 54 and {r['file'] for r in artifacts} == expected
        for row in artifacts:
            assert sha(directory / row['file']) == row['sha256']
    native = native_paths(ROOT / 'early_835')
    assert {p.name for p in native} == expected
    source = json.loads((ROOT / 'early_837/manifest.json').read_text())
    for path in native:
        assert sha(path) == source['native_source'][path.stem]
    provenance.update(input_manifest_sha256=sha(INPUT / 'manifest.json'),
        independent_input_sha256=sha(REVIEW), caller_source_sha256=sha(Path(__file__).resolve()),
        fitcore_source_sha256=sha(REPO / 'models_v2/gl3v/gibrid/fitcore839.py'),
        scope='DEV2016_2018_HISTORICAL_FIT_NO_CURRENTY_OR_QUALITY')
    return paths, provenance


def run(check=False):
    paths, provenance = preflight()
    from .input837 import sha
    from .screen838 import describe
    from .screen831 import save_npz
    from .fitcore839 import fit_issue, CERT
    from .screen839 import potential_gates
    source_manifest = json.loads((INPUT / 'manifest.json').read_text())
    if not check:
        DIR.mkdir(exist_ok=True)
        assert not list(DIR.glob('*')), 'preserve any previous fit/STOP'
    manifest, personal, support, certificates = dict(provenance=provenance, arrays={}), [], [], []
    for path in paths:
        tag, block, h_text = path.stem.split('_')
        h = int(h_text)
        with np.load(path, allow_pickle=False) as archive:
            assert set(archive.files) == set(source_manifest['arrays'][path.stem])
            arrays = {key: archive[key].copy() for key in archive.files}
        for key, value in arrays.items():
            assert describe(value) == source_manifest['arrays'][path.stem][key]
        assert int(arrays['h']) == h and str(arrays['target_anchor']) == f'L_J_h{h}'
        cold = bool(arrays['global_cold'])
        take = np.flatnonzero(arrays['selected']) if not cold else np.empty(0, int)
        ratio, anchor, from_b = np.empty(0), np.empty(0), np.empty(0)
        if not cold:
            with np.load(ROOT / 'early_835' / path.name, allow_pickle=False) as archive:
                for key in ('train_s', 'train_i', 'train_v'):
                    np.testing.assert_array_equal(archive[key], arrays[key])
                assert str(archive['target_anchor']) == f'L_J_h{h}'  # native835 has anchor, not h scalar
                ratio, anchor = archive['train_r'][take], archive['train_LJ'][take]
                from_b = archive['train_r_source_Y_over_B'][take]*archive['train_B'][take]
            np.testing.assert_allclose(ratio*anchor, from_b, rtol=2.e-14, atol=1.e-15)
            v, s = arrays['train_v'][take], arrays['train_s'][take]
            assert ((s < v[:, 0]) & (v[:, 0] < v[:, 1]) & (v[:, 1] < v[:, 2]) & (v[:, 2] < arrays['cut'])).all()
        with np.load(ROOT / 'early_838' / path.name, allow_pickle=False) as archive:
            old = archive['forecasts']
        descriptor = describe(old)
        assert descriptor['shape'] == arrays['C838_forecasts_shape'].tolist()
        assert descriptor['dtype'] == str(arrays['C838_forecasts_dtype'])
        assert descriptor['sha256'] == str(arrays['C838_forecasts_sha256'])
        assert int(arrays['C838_head_index']) == 2
        assert sha(ROOT / 'early_838' / path.name) == str(arrays['immutable_C838_sha256'])
        output = fit_issue(arrays, ratio, old[2].copy())
        for i, name in enumerate(arrays['names']):
            valid = arrays['private_ready'][:, i] & arrays['eligible'][:, i]
            si = valid & (abs(np.log(output['forecasts'][2, :, i]/output['forecasts'][1, :, i])) > 1.e-12)
            sk = valid & (abs(np.log(output['forecasts'][2, :, i]/output['forecasts'][3, :, i])) > 1.e-12)
            supported = bool(arrays['rank_pass'] and arrays['active'][i] and valid.sum() >= 22 and si.sum() >= 22 and sk.sum() >= 22)
            personal.append(dict(branch=tag, block=block, h=h, ticker=name, private_active=int(arrays['active'][i]),
                rows=int(arrays['counts'][i]), ready=int(valid.sum()), different_SI=int(si.sum()),
                different_SK=int(sk.sum()), common_only=int(arrays['common_only'][:, i].sum()), active=int(supported)))
        count = sum(row['active'] for row in personal[-17:])
        support.append(dict(branch=tag, block=block, h=h, active_names=count, potential=int(count >= 9)))
        for k, rule in enumerate(('I', 'S')):
            certificates.append(dict(branch=tag, block=block, h=h, rule=rule, fitted=int(output['fitted'][k]),
                parameter_source=output['parameter_source'][k], certificate_scope=output['certificate_scope'][k],
                **{field: value for field, value in zip(CERT, output['certificate'][k])}))
        arrays.update(output, historical_r=ratio, historical_LJ=anchor, historical_Y_from_B=from_b,
            input_metadata_sha256=np.array(sha(path)))
        manifest['arrays'][path.stem] = save_npz(DIR / path.name, arrays, check)
        print(tag, block, h, int(arrays['m']), count, flush=True)
    assert len(personal) == 918 and len(certificates) == 108
    gates = potential_gates(support)
    gates = [{('passed' if key == 'potential' else key): value for key, value in row.items()} for row in gates]
    verdict = dict(actual_support_passed=all(row['passed'] for row in gates), currentY=False, quality=False,
        C_forecasts_decoded=True, historical_selected_responses_read=True, old_coefficients_read=False,
        next_phase='WAIT_INDEPENDENT_AND_SCORER_FREEZE' if all(row['passed'] for row in gates) else 'STOP_BEFORE_QUALITY')
    payload = {'personal.csv': pd.DataFrame(personal).to_csv(index=False).encode(),
        'support.csv': pd.DataFrame(support).rename(columns={'potential': 'active'}).to_csv(index=False).encode(),
        'gate.csv': pd.DataFrame(gates).to_csv(index=False).encode(),
        'certificates.csv': pd.DataFrame(certificates).to_csv(index=False).encode(),
        'verdict.json': json.dumps(verdict, sort_keys=True, indent=2).encode(),
        'manifest.json': json.dumps(manifest, sort_keys=True, indent=2).encode()}
    for name, value in payload.items():
        target = DIR / name
        if check:
            assert target.read_bytes() == value, target
        else:
            with target.open('xb') as stream:
                stream.write(value)
    print('ACTUAL SUPPORT', sum(row['passed'] for row in gates), '/6; NO CURRENT TARGETS / NO QUALITY')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        from docs.plany.gibrid.prospective_839.fit_synthetic import main
        main()
    elif '--support' in sys.argv:
        run('--check' in sys.argv)
    else:
        raise SystemExit('use --self-test or --support [--check]; separate root historical fit gate required')
