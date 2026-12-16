"""R1 input/precontrol export only. Never opens responses or performs a fit."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .input838 import ROOT, guard

DIR = ROOT / 'early_838_inputs'


def describe(array):
    return dict(shape=list(array.shape), dtype=str(array.dtype), sha256=sha256(array.tobytes()).hexdigest())


def metadata(index, origin, z, c, q, vintage, common, query_z, query_c, query_q,
             source_known, pathreason, parent, legacy_valid):
    from .core838 import active_set
    active, counts, vintages, pairs = active_set(index, vintage, q, common)
    selected = common & active[index]
    d = len(np.unique(origin[selected]))
    weights = np.zeros(len(index))
    weights[selected] = d/(17.*counts[index[selected]])
    np.testing.assert_allclose(weights.sum(), d*active.sum()/17., atol=1.e-12)
    common_ready = source_known[:, None] & (pathreason == 0) & np.isfinite(parent) & (parent > 0)
    private_ready = common_ready & active[None, :] & legacy_valid & np.isfinite(query_z).all(2)
    eligible = common_ready & (~active[None, :] | private_ready) & (active.sum() >= 9)
    common_only = eligible & ~active[None, :]
    rank_c = rank_cq = 0
    residual_max = np.nan
    if selected.any():
        basis = np.column_stack((np.ones(int(selected.sum())), c[selected]))
        scale = np.sqrt(weights[selected])[:, None]
        coef = np.linalg.lstsq(scale*basis, scale*q[selected], rcond=1.e-12)[0]
        residual = q[selected]-np.einsum('np,pk->nk', basis, coef, optimize=False)
        rank_c = int(np.linalg.matrix_rank(scale*basis, tol=1.e-12))
        rank_cq = int(np.linalg.matrix_rank(scale*np.column_stack((basis, q[selected])), tol=1.e-12))
        residual_max = float(abs(residual).max())
    if not all(np.isfinite(value[selected]).all() for value in (z, c, q)):
        raise ValueError('unknown active training design')
    if not (np.isfinite(query_c[source_known]).all() and np.isfinite(query_q[source_known]).all()):
        raise ValueError('source-known query basis nonfinite')
    return dict(active=active, counts=counts, vintage_counts=vintages, q_counts=pairs,
        selected=selected, weights=weights, D=np.array(d), m=np.array(int(active.sum())),
        common_ready=common_ready, private_ready=private_ready, eligible=eligible,
        common_only=common_only, fallback=~eligible, private_cold=~active,
        rank_c=np.array(rank_c), rank_cq=np.array(rank_cq), q_residual_max=np.array(residual_max))


def run(check=False):
    provenance = guard(caller=__file__)
    # Imports below cannot occur before the R1/source/caller gate.
    from .screen837 import native_paths, unique_personal
    from .screen831 import save_npz
    from .input837 import sha
    provenance.update(caller_source_sha256=sha(Path(__file__).resolve()),
        native835_manifest_sha256=sha(ROOT / 'early_835/manifest.json'),
        source837_manifest_sha256=sha(ROOT / 'early_837/manifest.json'),
        independent837_sha256=sha(ROOT / 'review_837/validation.json'))
    paths = native_paths(ROOT / 'early_835')
    old_manifest = json.loads((ROOT / 'early_835/manifest.json').read_text())
    source_manifest = json.loads((ROOT / 'early_837/manifest.json').read_text())
    verification = json.loads((ROOT / 'review_837/validation.json').read_text())
    hashes = {row['file']: row['sha256'] for row in verification['artifacts']}
    assert set(hashes) == {path.name for path in paths}
    for path in paths:
        assert sha(path) == source_manifest['native_source'][path.stem]
        assert sha(ROOT / 'early_837' / path.name) == hashes[path.name]
    if not check:
        DIR.mkdir(exist_ok=True)
        assert not list(DIR.glob('*')), 'do not overwrite input precontrol'
    source_keys = ('source_known', 'source_value', 'source_vintage', 'source_earliest_origin',
        'source_observation', 'source_body_sha', 'source_observation_age', 'source_vintage_age', 'q', 'c')
    old_keys = ('names', 'train_s', 'train_v', 'train_i', 'train_z', 'train_pathvalid',
                'query_s', 'query_z', 'query_LJ', 'query_valid', 'h', 'cut', 'target_anchor', 'q0')
    keep = old_keys + tuple(prefix+key for prefix in ('train_', 'query_') for key in source_keys)
    people, blocks, manifest = [], [], dict(provenance=provenance, arrays={})
    for path in paths:
        tag, block, h_text = path.stem.split('_')
        h, hi = int(h_text), (1, 5, 22).index(int(h_text))
        with np.load(ROOT / 'early_837' / path.name, allow_pickle=False) as old:
            arrays = {key: old[key].copy() for key in keep}
        for key, value in arrays.items():
            assert describe(value) == source_manifest['files'][path.stem][key]
        with np.load(path, allow_pickle=False) as native:
            reason = native['query_pathreason'].copy()
        assert describe(reason) == old_manifest[path.stem]['query_pathreason']
        arrays['query_pathreason'] = reason
        assert int(arrays['h']) == h and str(arrays['target_anchor']) == f'L_J_h{h}'
        index, s, v = arrays['train_i'], arrays['train_s'], arrays['train_v']
        assert (v[:, 2] < arrays['cut']).all() and (s < v[:, hi]).all()
        for j in range(17):
            take = index == j
            unique_personal(s[take], v[take, hi])
        common = arrays['train_pathvalid'] & arrays['train_source_known']
        control = metadata(index, s, arrays['train_z'], arrays['train_c'], arrays['train_q'],
            arrays['train_source_vintage'], common, arrays['query_z'], arrays['query_c'],
            arrays['query_q'], arrays['query_source_known'], reason, arrays['query_LJ'], arrays['query_valid'])
        arrays.update(train_common=common, **control)
        potential = 0
        for j, name in enumerate(arrays['names']):
            query_count = int(control['private_ready'][:, j].sum())
            supported = bool(control['active'][j] and query_count >= 22 and int(control['m']) >= 9)
            potential += supported
            take = common & (index == j)
            ranges = {}
            for label in ('q', 'c'):
                values = arrays['train_'+label][take]
                for column in range(values.shape[1]):
                    ranges[f'{label}{column}_min'] = float(values[:, column].min()) if len(values) else np.nan
                    ranges[f'{label}{column}_max'] = float(values[:, column].max()) if len(values) else np.nan
            people.append(dict(branch=tag, block=block, h=h, ticker=name,
                rows=int(control['counts'][j]), vintages=int(control['vintage_counts'][j]),
                q_states=int(control['q_counts'][j]), private_active=int(control['active'][j]),
                private_ready=query_count, common_ready=int(control['common_ready'][:, j].sum()),
                common_only=int(control['common_only'][:, j].sum()), potential=int(supported), **ranges))
        blocks.append(dict(branch=tag, block=block, h=h, m=int(control['m']), D=int(control['D']),
            weight_sum=float(control['weights'].sum()), potential_names=potential, potential=int(potential >= 9)))
        arrays.update(native835_sha256=np.array(sha(path)), source837_sha256=np.array(hashes[path.name]))
        manifest['arrays'][path.stem] = save_npz(DIR / path.name, arrays, check)
        print(tag, block, h, int(control['m']), int(control['D']), potential, flush=True)
    table, gates = pd.DataFrame(blocks), []
    for (tag, h), group in table.groupby(['branch', 'h']):
        quarterly = group.block.str.contains('Q')
        count, total = int(group.loc[quarterly, 'potential'].sum()), int(quarterly.sum())
        outer = int(group.loc[~quarterly, 'potential'].item())
        gates.append(dict(branch=tag, h=h, quarters=count, total_quarters=total, outer=outer,
                          potential=int(count*4 >= total*3 and outer)))
    payload = {'precontrol_personal.csv': pd.DataFrame(people).to_csv(index=False).encode(),
        'precontrol_blocks.csv': table.to_csv(index=False).encode(),
        'precontrol_gate.csv': pd.DataFrame(gates).to_csv(index=False).encode(),
        'manifest.json': json.dumps(manifest, sort_keys=True, indent=2).encode()}
    for name, value in payload.items():
        target = DIR / name
        if check:
            assert target.read_bytes() == value, target
        else:
            with target.open('xb') as stream:
                stream.write(value)
    print('PRECONTROL', sum(row['potential'] for row in gates), '/6; potential only, no response or fit')


def self_test():
    rng = np.random.default_rng(8382)
    counts = np.array([30]*9+[0, 6, 21, 0, 6, 21, 0, 6])
    index = np.repeat(np.arange(17), counts)
    origin = np.concatenate([np.arange(count)+2*i for i, count in enumerate(counts)])
    z, c = rng.normal(size=(len(index), 3)), rng.normal(size=(len(index), 3))
    q = np.column_stack((np.tanh(origin/10.), np.tanh(origin/20.)))
    query_z, query_c, query_q = rng.normal(size=(4, 17, 3)), np.zeros((4, 3)), np.zeros((4, 2))
    query_z[:, 9:] = np.nan
    query_z[0, 0] = np.nan
    legacy = np.ones((4, 17), bool); legacy[:, 9:] = False
    source_known = np.array([1, 1, 0, 1], bool)
    query_c[2], query_q[2] = np.nan, np.nan
    reason = np.zeros((4, 17), np.int8); reason[1, 1] = 4
    result = metadata(index, origin, z, c, q, origin//5, np.ones(len(index), bool),
        query_z, query_c, query_q, source_known, reason, np.ones((4, 17)), legacy)
    assert int(result['D']) == 46 and int(result['m']) == 9
    assert not result['eligible'][0, 0] and not result['eligible'][1, 1]
    assert result['common_only'][0, 9] and not result['eligible'][2].any()
    assert (result['weights'][~result['selected']] == 0).all()
    np.testing.assert_array_equal(result['active'], np.arange(17) < 9)
    print('PASS: input-only union-D/fixed17/zero-inactive/mixed source-path-private masks; no readers')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        self_test()
    elif '--inputs' in sys.argv:
        run('--check' in sys.argv)
    else:
        raise SystemExit('use --self-test or --inputs [--check]; no model fit')
