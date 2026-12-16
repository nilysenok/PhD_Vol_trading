"""R1 gated historical ordinary fit/support; no current targets or quality reader."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .input838 import ROOT, REPO, guard

INPUT = ROOT / 'early_838_inputs'
DIR = ROOT / 'early_838'
REVIEW = ROOT / 'review_838/input_validation.json'
CERT = ('raw', 'delta', 'penalty', 'gradient_inf', 'gradient_l2',
        'iterations', 'backtracks', 'overflow_trials', 'objective_zero')


def preflight():
    provenance = guard(caller=__file__)
    from .input837 import frozen, sha
    from .screen837 import native_paths
    frozen(REPO / 'models_v2/gl3v/gibrid/screen838.py')
    frozen(REVIEW)
    for name in ('manifest.json', 'precontrol_gate.csv', 'precontrol_blocks.csv', 'precontrol_personal.csv'):
        frozen(INPUT / name)
    review = json.loads(REVIEW.read_text())
    assert review['passed'] and review['files'] == 54 and review['personal'] == 918
    for key in ('arrays_passed', 'masks_passed', 'D_passed', 'source_join', 'raw_past_pathreason', 'raw_hclock'):
        assert review[key] is True
    for key in ('response_arrays_read', 'fit', 'currentY', 'coefficients_read'):
        assert review[key] is False
    paths = native_paths(ROOT / 'early_835')
    expected = {path.name for path in paths}
    assert {path.name for path in INPUT.glob('*.npz')} == expected
    assert len(review['artifacts']) == 54
    assert {row['file'] for row in review['artifacts']} == expected
    for artifact in review['artifacts']:
        assert sha(INPUT / artifact['file']) == artifact['sha256']
    source = json.loads((ROOT / 'early_837/manifest.json').read_text())
    for path in paths:
        assert sha(path) == source['native_source'][path.stem]
    gate = pd.read_csv(INPUT / 'precontrol_gate.csv')
    assert len(gate) == 6 and gate.potential.eq(1).all(), 'potential gate required before historical fit'
    provenance.update(input_manifest_sha256=sha(INPUT / 'manifest.json'),
        independent_input_sha256=sha(REVIEW), caller_source_sha256=sha(Path(__file__).resolve()))
    return paths, provenance


def free_index(ids, width):
    return np.array([[0, int(i), k] for i in ids for k in range(3)] +
                    [[1, -1, k] for k in range(width)], dtype=int)


def run(check=False):
    paths, provenance = preflight()
    from .core838 import design, solve, unpack, predict, SHARED
    from .screen838 import describe
    from .screen831 import save_npz
    from .input837 import sha
    input_manifest = json.loads((INPUT / 'manifest.json').read_text())
    if not check:
        DIR.mkdir(exist_ok=True)
        assert not list(DIR.glob('*')), 'preserve any previous fit/STOP export'
    manifest, personal, support, certificates = dict(provenance=provenance, arrays={}), [], [], []
    for native_path in paths:
        tag, block, h_text = native_path.stem.split('_')
        h, hi = int(h_text), (1, 5, 22).index(int(h_text))
        with np.load(INPUT / native_path.name, allow_pickle=False) as data:
            arrays = {key: data[key].copy() for key in data.files}
        assert set(arrays) == set(input_manifest['arrays'][native_path.stem])
        for key, value in arrays.items():
            assert describe(value) == input_manifest['arrays'][native_path.stem][key]
        assert str(arrays['target_anchor']) == f'L_J_h{h}' and int(arrays['h']) == h
        active = arrays['active']
        global_ready = int(arrays['m']) >= 9
        selected = arrays['selected'] if global_ready else np.zeros(len(arrays['train_s']), bool)
        take = np.flatnonzero(selected)
        ratio, anchor, from_b = np.empty(0), np.empty(0), np.empty(0)
        # Only selected ACTIVE native responses enter this stage or its objective.
        if global_ready:
            with np.load(native_path, allow_pickle=False) as native:
                ratio = native['train_r'][take]
                anchor = native['train_LJ'][take]
                from_b = native['train_r_source_Y_over_B'][take]*native['train_B'][take]
            np.testing.assert_allclose(ratio*anchor, from_b, rtol=2.e-14, atol=1.e-15)
            assert (arrays['train_v'][take, 2] < arrays['cut']).all()
            assert (arrays['train_s'][take] < arrays['train_v'][take, hi]).all()
        private, shared = np.zeros((3, 17, 3)), np.zeros((3, 6))
        cert_values, fitted = np.full((3, len(CERT)), np.nan), np.zeros(3, bool)
        costs = []
        for k, rule in enumerate(('N', 'A', 'V')):
            if global_ready:
                problem = design(arrays['train_i'][take], arrays['train_s'][take], arrays['train_z'][take],
                    arrays['train_c'][take], arrays['train_q'][take], active, rule)
                np.testing.assert_array_equal(problem['take'], np.arange(len(take)))
                np.testing.assert_array_equal(problem['counts'][active], arrays['counts'][active])
                assert problem['D'] == int(arrays['D'])
                np.testing.assert_array_equal(problem['weights'], arrays['weights'][take])
                beta, certificate = solve(problem['x'], ratio, problem['weights'], problem['pen'])
                certificate['objective_zero'] = float(np.dot(problem['weights'], ratio))
                assert certificate['raw'] <= certificate['objective_zero']+1.e-11*max(1., certificate['objective_zero'])
                private[k], shared[k] = unpack(beta, problem['ids'], rule)
                cert_values[k] = [certificate[field] for field in CERT]
                fitted[k] = True
                costs.append(certificate['raw'])
                arrays.update({f'design_{rule}': problem['x'], f'penalty_{rule}': problem['pen'],
                    f'beta_free_{rule}': beta, f'free_index_{rule}': free_index(problem['ids'], SHARED[rule])})
            else:
                arrays.update({f'design_{rule}': np.empty((0, 0)), f'penalty_{rule}': np.empty(0),
                    f'beta_free_{rule}': np.empty(0), f'free_index_{rule}': np.empty((0, 3), int)})
            certificates.append(dict(branch=tag, block=block, h=h, rule=rule, fitted=int(fitted[k]),
                **{field: value for field, value in zip(CERT, cert_values[k])}))
        if costs:
            assert costs[2] <= costs[1]+1.e-10*max(1., abs(costs[1]))
            assert costs[1] <= costs[0]+1.e-10*max(1., abs(costs[0]))
        forecasts, details = predict(private, shared, active, arrays['query_LJ'], arrays['query_z'],
            arrays['query_c'], arrays['query_q'], arrays['q0'], arrays['query_source_known'],
            arrays['query_pathreason'] == 0, arrays['query_valid'])
        for key in ('common_ready', 'private_ready', 'private_cold', 'common_only', 'eligible', 'fallback'):
            np.testing.assert_array_equal(details[key], arrays[key])
        for j, name in enumerate(arrays['names']):
            valid = details['eligible'][:, j]
            va = abs(np.log(forecasts[2, :, j]/forecasts[1, :, j])) > 1.e-12
            vk = abs(np.log(forecasts[2, :, j]/forecasts[3, :, j])) > 1.e-12
            ready = bool(active[j] and valid.sum() >= 22 and va.sum() >= 22 and vk.sum() >= 22)
            personal.append(dict(branch=tag, block=block, h=h, ticker=name, private_active=int(active[j]),
                rows=int(arrays['counts'][j]), ready=int(valid.sum()), different_VA=int(va.sum()),
                different_VK=int(vk.sum()), common_only=int(details['common_only'][:, j].sum()), active=int(ready)))
        count = sum(row['active'] for row in personal[-17:])
        support.append(dict(branch=tag, block=block, h=h, active_names=count, active=int(count >= 9)))
        arrays.update(fit_selected=selected, fit_row_index=take, historical_r=ratio,
            historical_LJ=anchor, historical_Y_from_B=from_b, beta_private=private, beta_shared=shared,
            certificate=cert_values, certificate_fields=np.array(CERT), fitted=fitted,
            forecasts=forecasts, uncapped=details['uncapped'], capped=details['capped'],
            input_metadata_sha256=np.array(sha(INPUT / native_path.name)))
        manifest['arrays'][native_path.stem] = save_npz(DIR / native_path.name, arrays, check)
        print(tag, block, h, int(arrays['m']), count, flush=True)
    table, gates = pd.DataFrame(support), []
    for (tag, h), group in table.groupby(['branch', 'h']):
        quarterly = group.block.str.contains('Q')
        wins, n = int(group.loc[quarterly, 'active'].sum()), int(quarterly.sum())
        outer = int(group.loc[~quarterly, 'active'].item())
        gates.append(dict(branch=tag, h=h, quarters=wins, total_quarters=n, outer=outer,
                          passed=int(wins*4 >= n*3 and outer)))
    assert len(personal) == 918 and len(certificates) == 162
    payload = {'personal.csv': pd.DataFrame(personal).to_csv(index=False).encode(),
        'support.csv': table.to_csv(index=False).encode(), 'gate.csv': pd.DataFrame(gates).to_csv(index=False).encode(),
        'certificates.csv': pd.DataFrame(certificates).to_csv(index=False).encode(),
        'manifest.json': json.dumps(manifest, sort_keys=True, indent=2).encode()}
    for name, value in payload.items():
        target = DIR / name
        if check:
            assert target.read_bytes() == value, target
        else:
            with target.open('xb') as stream:
                stream.write(value)
    print('ACTUAL SUPPORT', sum(row['passed'] for row in gates), '/6; no current targets or quality')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        from .core838 import self_test
        self_test()
    elif '--support' in sys.argv:
        run('--check' in sys.argv)
    else:
        raise SystemExit('use --self-test or --support [--check]; historical fit requires signed input gate')
