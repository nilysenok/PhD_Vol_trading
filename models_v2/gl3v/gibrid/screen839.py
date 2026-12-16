"""K842 metadata-only anchored rank precontrol; no responses/coefficients/fit."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .input839 import ROOT, REPO, guard

INPUT, CONTROL, DIR = (ROOT / name for name in ('early_838_inputs', 'early_838', 'early_839_inputs'))
SOURCE_KEYS = ('source_known', 'source_value', 'source_vintage', 'source_earliest_origin',
    'source_observation', 'source_body_sha', 'source_observation_age', 'source_vintage_age', 'q', 'c')
BASE_KEYS = ('names', 'train_s', 'train_v', 'train_i', 'train_z', 'train_pathvalid',
    'query_s', 'query_z', 'query_LJ', 'query_valid', 'h', 'cut', 'target_anchor', 'q0')
MASK_KEYS = ('train_common', 'active', 'counts', 'vintage_counts', 'q_counts', 'selected', 'weights',
    'D', 'm', 'common_ready', 'private_ready', 'eligible', 'common_only', 'fallback', 'private_cold',
    'rank_c', 'rank_cq', 'q_residual_max', 'query_pathreason', 'native835_sha256', 'source837_sha256')
ALLOWED = frozenset(BASE_KEYS+MASK_KEYS+tuple(p+k for p in ('train_', 'query_') for k in SOURCE_KEYS))


def preflight():
    provenance = guard(caller=__file__)
    from .input837 import frozen, sha
    from .screen837 import native_paths
    for module in ('screen837.py', 'screen838.py'):
        frozen(REPO / 'models_v2/gl3v/gibrid' / module)
    for directory, review_name in ((INPUT, 'input_validation.json'), (CONTROL, 'fit_validation.json')):
        paths = native_paths(directory)  # assert exact54 BEFORE np.load
        review_path = ROOT / 'review_838' / review_name
        frozen(review_path)
        review = json.loads(review_path.read_text())
        assert review['passed'] and review['files'] == 54
        assert {row['file'] for row in review['artifacts']} == {p.name for p in paths}
        for row in review['artifacts']:
            assert sha(directory / row['file']) == row['sha256'], 'all whole files checked before readers'
        if directory == INPUT:
            assert all(review[k] is True for k in ('arrays_passed', 'masks_passed', 'D_passed',
                'source_join', 'raw_past_pathreason', 'raw_hclock'))
            assert all(review[k] is False for k in ('response_arrays_read', 'fit', 'currentY', 'coefficients_read'))
    provenance.update(caller_source_sha256=sha(Path(__file__).resolve()),
        metadata838_manifest_sha256=sha(INPUT / 'manifest.json'),
        immutable_C838_manifest_sha256=sha(CONTROL / 'manifest.json'),
        C_rule='original immutable V838; no coefficient/forecast payload decoded in metadata stage')
    return native_paths(INPUT), provenance


def metadata(arrays):
    from .core839 import design, rank_gate
    take, active = np.flatnonzero(arrays['selected']), arrays['active']
    m = int(arrays['m'])
    result = dict(mu=np.full((17, 2), np.nan), nu=np.full((17, 3), np.nan),
        helmert=np.zeros((m, max(0, m-1))), rank_pass=np.array(False), rank=np.array(0),
        required_rank=np.array(2*max(0, m-1)), reference=np.array(np.nan), tolerance=np.array(np.nan),
        nuisance_rank=np.array(0), augmented_rank=np.array(0), nuisance_singular_values=np.empty(0),
        augmented_singular_values=np.empty(0), residual_singular_values=np.empty(0),
        design_columns_I=np.array(0), design_columns_S=np.array(0),
        global_cold=np.array(m < 9), potential=np.array(False))
    if m < 9:
        return result
    problems = [design(arrays['train_i'][take], arrays['train_s'][take], arrays['train_z'][take],
        arrays['train_c'][take], arrays['train_q'][take], active, rule) for rule in ('I', 'S')]
    for problem in problems:
        np.testing.assert_array_equal(problem['take'], np.arange(len(take)))
        np.testing.assert_array_equal(problem['weights'], arrays['weights'][take])
        np.testing.assert_array_equal(problem['counts'][active], arrays['counts'][active])
        assert problem['D'] == int(arrays['D'])
    rank = rank_gate(*problems)
    result.update({k: np.asarray(v) for k, v in rank.items() if k != 'passed'})
    result.update(mu=problems[1]['mu'], nu=problems[1]['nu'], helmert=problems[1]['helmert'],
        rank_pass=np.array(rank['passed']), potential=np.array(rank['passed']),
        design_columns_I=np.array(problems[0]['x'].shape[1]), design_columns_S=np.array(problems[1]['x'].shape[1]))
    return result


def potential_gates(blocks):
    gates = []
    for (tag, h), group in pd.DataFrame(blocks).groupby(['branch', 'h']):
        quarterly = group.block.str.contains('Q')
        count, total = int(group.loc[quarterly, 'potential'].sum()), int(quarterly.sum())
        outer = int(group.loc[~quarterly, 'potential'].item())
        assert total == (4 if tag == 'full' else 12)
        gates.append(dict(branch=tag, h=int(h), quarters=count, total_quarters=total, outer=outer,
                          potential=int(count*4 >= total*3 and outer)))
    assert len(gates) == 6
    return gates


def run(check=False):
    paths, provenance = preflight()
    from .input837 import sha
    from .screen831 import save_npz
    from .screen838 import describe, metadata as r1_metadata
    from .screen837 import unique_personal
    old = json.loads((INPUT / 'manifest.json').read_text())
    controls = json.loads((CONTROL / 'manifest.json').read_text())
    if not check:
        DIR.mkdir(exist_ok=True)
        assert not list(DIR.glob('*')), 'preserve any previous precontrol/STOP'
    manifest, people, blocks = dict(provenance=provenance, arrays={}), [], []
    for path in paths:
        tag, block, h_text = path.stem.split('_')
        h = int(h_text)
        assert set(old['arrays'][path.stem]) == ALLOWED, 'metadata field allowlist before payload access'
        with np.load(path, allow_pickle=False) as archive:
            assert set(archive.files) == ALLOWED
            arrays = {key: archive[key].copy() for key in sorted(ALLOWED)}
        for key, value in arrays.items():
            assert describe(value) == old['arrays'][path.stem][key]
        assert int(arrays['h']) == h and str(arrays['target_anchor']) == f'L_J_h{h}'
        s, v = arrays['train_s'], arrays['train_v']
        assert ((s < v[:, 0]) & (v[:, 0] < v[:, 1]) & (v[:, 1] < v[:, 2]) & (v[:, 2] < arrays['cut'])).all()
        for i in range(17):
            unique_personal(s[arrays['train_i'] == i], v[arrays['train_i'] == i, (1, 5, 22).index(h)])
        previous = r1_metadata(arrays['train_i'], s, arrays['train_z'], arrays['train_c'], arrays['train_q'],
            arrays['train_source_vintage'], arrays['train_common'], arrays['query_z'], arrays['query_c'],
            arrays['query_q'], arrays['query_source_known'], arrays['query_pathreason'], arrays['query_LJ'], arrays['query_valid'])
        for key, value in previous.items():
            np.testing.assert_array_equal(value, arrays[key])
        extra = metadata(arrays)
        arrays.update(extra, metadata838_sha256=np.array(sha(path)), immutable_C838_sha256=np.array(sha(CONTROL / path.name)))
        descriptor = controls['arrays'][path.stem]['forecasts']
        arrays.update(C838_forecasts_shape=np.array(descriptor['shape']), C838_forecasts_dtype=np.array(descriptor['dtype']),
                      C838_forecasts_sha256=np.array(descriptor['sha256']), C838_head_index=np.array(2))
        for i, name in enumerate(arrays['names']):
            people.append(dict(branch=tag, block=block, h=h, ticker=name, active=int(arrays['active'][i]),
                rows=int(arrays['counts'][i]), private_ready=int(arrays['private_ready'][:, i].sum()),
                common_only=int(arrays['common_only'][:, i].sum()), rank_pass=int(extra['rank_pass'])))
        blocks.append(dict(branch=tag, block=block, h=h, m=int(arrays['m']), D=int(arrays['D']),
            rank=int(extra['rank']), required_rank=int(extra['required_rank']), reference=float(extra['reference']),
            tolerance=float(extra['tolerance']), nuisance_rank=int(extra['nuisance_rank']),
            augmented_rank=int(extra['augmented_rank']), potential=int(extra['potential'])))
        manifest['arrays'][path.stem] = save_npz(DIR / path.name, arrays, check)
        print(tag, block, h, int(arrays['m']), int(extra['rank']), int(extra['potential']), flush=True)
    gates = potential_gates(blocks)
    passed = all(row['potential'] for row in gates)
    verdict = dict(global_potential_passed=passed, technical_failure=False,
        next_phase='WAIT_INDEPENDENT_AND_SEPARATE_FIT_FREEZE' if passed else 'STOP_BEFORE_ALL_NEW_FITS_AND_QUALITY',
        response_arrays_read=False, coefficients_read=False, fit=False, currentY=False)
    payload = {'precontrol_personal.csv': pd.DataFrame(people).to_csv(index=False).encode(),
        'precontrol_blocks.csv': pd.DataFrame(blocks).to_csv(index=False).encode(),
        'precontrol_gate.csv': pd.DataFrame(gates).to_csv(index=False).encode(),
        'verdict.json': json.dumps(verdict, sort_keys=True, indent=2).encode(),
        'manifest.json': json.dumps(manifest, sort_keys=True, indent=2).encode()}
    for name, value in payload.items():
        target = DIR / name
        if check:
            assert target.read_bytes() == value, target
        else:
            with target.open('xb') as stream:
                stream.write(value)
    print('GLOBAL POTENTIAL', sum(row['potential'] for row in gates), '/6; NO FIT / NO QUALITY')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        from docs.plany.gibrid.prospective_839.input_synthetic import main
        main()
    elif '--inputs' in sys.argv:
        run('--check' in sys.argv)
    else:
        raise SystemExit('use --self-test or metadata --inputs [--check]; root freeze required')
