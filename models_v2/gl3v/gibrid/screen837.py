"""K840 guarded dev input/support export; no current target or loss reader."""
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .input837 import REPO, ROOT, PUBLIC, ADMISSION, CODE_PATHS, admitted_archive, fixed_q0, source_fields, sha, guard, frozen

DIR = ROOT / 'early_837'


def native_paths(directory):
    expected = set()
    for tag, year in (('full', 2016), ('T2019', 2018)):
        blocks = [f'{y}Q{q}' for y in range(2015, year) for q in (1, 2, 3, 4)] + [str(year)]
        expected.update(f'{tag}_{block}_{h}.npz' for block in blocks for h in (1, 5, 22))
    actual = {path.name for path in directory.glob('*.npz')}
    assert actual == expected and len(expected) == 54, 'exact dev54 read allowlist required before np.load'
    return [directory / name for name in sorted(expected)]


def input_summary(q, c):
    out = {}
    for label, values in (('q', q), ('c', c)):
        for column in range(values.shape[1]):
            out[f'{label}{column}_min'] = float(values[:, column].min()) if len(values) else np.nan
            out[f'{label}{column}_max'] = float(values[:, column].max()) if len(values) else np.nan
    if len(q):
        z = np.column_stack((np.ones(len(c)), c))
        residual = q - z @ np.linalg.lstsq(z, q, rcond=1.e-12)[0]
        out.update(rank_c=int(np.linalg.matrix_rank(z, tol=1.e-12)),
            rank_cq=int(np.linalg.matrix_rank(np.column_stack((z, q)), tol=1.e-12)),
            q_residual_max=float(abs(residual).max()))
    else:
        out.update(rank_c=0, rank_cq=0, q_residual_max=np.nan)
    return out


def unique_personal(s, v):
    if len(np.unique(s)) != len(s) or len(np.unique(v)) != len(v):
        raise ValueError('duplicate personal origin or target date')


def run(check=False):
    # Neither a native NPZ nor a model/history module is opened before these gates.
    api, admission = admitted_archive()
    paths = native_paths(ROOT / 'early_835')
    native_manifest_path = ROOT / 'early_835/manifest.json'
    frozen(native_manifest_path)
    native_manifest = json.loads(native_manifest_path.read_text())
    assert set(native_manifest) == {path.stem for path in paths}
    from .screen831 import save_npz
    from . import queue837 as kernel
    q0, q0_source = fixed_q0(api, admission)
    if not check:
        DIR.mkdir(exist_ok=True)
        assert not list(DIR.glob('*')), 'signed export must not overwrite previous files'
    manifest = {'source_admission_sha256': sha(ADMISSION),
                'source_manifest_sha256': sha(PUBLIC / 'manifest.json'),
                'source_linkage_sha256': sha(PUBLIC / 'LINKAGE.json'),
                'card_sha256': sha(ROOT / 'kartochki/K840_krug837.md'),
                'protocol_sha256': sha(ROOT / 'prospective_837/NATIVE_DRAFT.md'),
                'native_manifest_sha256': sha(native_manifest_path),
                'code_source_sha256': {path: sha(REPO / path) for path in CODE_PATHS},
                'native_source': {}, 'files': {}}
    manifest['files']['q0_source'] = save_npz(DIR / 'q0_source.npz', dict(q0=q0, **q0_source), check)
    personal, support = [], []
    keep = ('names', 'train_s', 'train_v', 'train_i', 'train_z', 'train_r',
            'train_LJ', 'train_B', 'train_r_source_Y_over_B', 'train_pathvalid',
            'query_s', 'query_z', 'query_LJ', 'query_valid', 'target_anchor')
    for path in paths:
        tag, block, h_text = path.stem.split('_')
        h, hi = int(h_text), (1, 5, 22).index(int(h_text))
        cut = np.datetime64(pd.Period(block, freq='Q' if 'Q' in block else 'Y').start_time, 'D')
        with np.load(path, allow_pickle=False) as old:
            arrays = {key: old[key].copy() for key in keep}
        for key, value in arrays.items():
            expected = native_manifest[path.stem][key]
            assert list(value.shape) == expected['shape'] and str(value.dtype) == expected['dtype']
            assert sha256(value.tobytes()).hexdigest() == expected['sha256']
        assert str(arrays['target_anchor']) == f'L_J_h{h}'
        s, v, idx = arrays['train_s'], arrays['train_v'], arrays['train_i']
        assert (v[:, 2] < cut).all() and (s < v[:, hi]).all()
        assert (arrays['query_s'] >= cut).all()
        np.testing.assert_allclose(arrays['train_r_source_Y_over_B'] * arrays['train_B'] /
            arrays['train_LJ'], arrays['train_r'], rtol=2.e-14, atol=1.e-15)
        train = source_fields(api, s, admission)
        query = source_fields(api, arrays['query_s'], admission)
        common = arrays['train_pathvalid'] & train['source_known']
        query_common = arrays['query_valid'] & query['source_known'][:, None]
        parent = arrays['query_LJ']
        forecasts = np.broadcast_to(parent, (5, *parent.shape)).copy()
        stats = np.full((*parent.shape, 12), np.nan)
        mass = np.full(forecasts.shape, np.nan)
        mu = np.full(forecasts.shape, np.nan)
        capped = np.zeros(forecasts.shape, bool)
        weights_known = np.zeros(parent.shape, bool)
        for j, name in enumerate(arrays['names']):
            original = idx == j
            unique_personal(s[original], v[original, hi])
            take = original & common
            source_summary = input_summary(train['q'][take], train['c'][take])
            forecasts[:, :, j], stats[:, j], details = kernel.issue(
                arrays['train_z'][take], arrays['query_z'][:, j],
                train['c'][take], query['c'], train['q'][take], query['q'], q0,
                arrays['train_r'][take], v[take, hi], train['source_vintage'][take],
                parent[:, j], query_common[:, j], detailed=True)
            mass[:, :, j], mu[:, :, j] = details['mass'], details['mu']
            capped[:, :, j], weights_known[:, j] = details['capped'], details['weights_known']
            ready = stats[:, j, 10] == 1
            changes = [abs(np.log(forecasts[2, :, j] / forecasts[k, :, j])) > 1.e-12
                       for k in (1, 3, 4)]
            personal.append(dict(branch=tag, block=block, h=h, ticker=name,
                original_rows=int(original.sum()), rows=int(take.sum()),
                vintages=len(np.unique(train['source_vintage'][take])),
                q_states=len(np.unique(train['q'][take], axis=0)), supported=int(ready.sum()),
                different_VA=int(changes[0].sum()), different_VM=int(changes[1].sum()),
                different_VK=int(changes[2].sum()),
                active=int(ready.sum() >= 22 and min(int(value.sum()) for value in changes) >= 22),
                **source_summary))
        active = sum(row['active'] for row in personal[-17:])
        support.append(dict(branch=tag, block=block, h=h, active_names=active, active=int(active >= 9)))
        arrays.update({f'train_{key}': value for key, value in train.items()})
        arrays.update({f'query_{key}': value for key, value in query.items()})
        arrays.update(h=np.array(h), cut=np.array(cut), q0=q0, train_common=common,
            query_common=query_common, forecasts=forecasts, stats=stats,
            mass=mass, mu=mu, capped=capped, weights_known=weights_known,
            source_admission_sha256=np.array(manifest['source_admission_sha256']),
            source_manifest_sha256=np.array(manifest['source_manifest_sha256']),
            native_source_sha256=np.array(sha(path)))
        manifest['native_source'][path.stem] = sha(path)
        manifest['files'][path.stem] = save_npz(DIR / path.name, arrays, check)
        print(tag, block, h, active, flush=True)
    assert len(support) == 54 and len(personal) == 918
    table = pd.DataFrame(support)
    gates = []
    for (tag, h), group in table.groupby(['branch', 'h']):
        quarterly = group.block.str.contains('Q')
        count, total = int(group.loc[quarterly, 'active'].sum()), int(quarterly.sum())
        outer = int(group.loc[~quarterly, 'active'].item())
        gates.append(dict(branch=tag, h=h, quarters=count, total_quarters=total, outer=outer,
                          passed=int(count * 4 >= total * 3 and outer)))
    payload = {'personal.csv': pd.DataFrame(personal).to_csv(index=False).encode(),
        'support.csv': table.to_csv(index=False).encode(),
        'gate.csv': pd.DataFrame(gates).to_csv(index=False).encode(),
        'manifest.json': json.dumps(manifest, sort_keys=True, indent=2).encode()}
    for name, value in payload.items():
        path = DIR / name
        if check:
            assert path.read_bytes() == value, path
        else:
            with path.open('xb') as stream:
                stream.write(value)
    print('SUPPORT', sum(row['passed'] for row in gates), '/6; no current targets or losses')


def self_test():
    unique_personal(np.arange(6), np.arange(6) + 22)
    for s, v in ((np.zeros(6), np.arange(6)), (np.arange(6), np.zeros(6))):
        try:
            unique_personal(s, v)
        except ValueError:
            pass
        else:
            raise AssertionError('duplicate personal clock accepted')
    from .queue837 import self_test as kernel_test
    from .input837 import self_test as input_test
    input_test()
    kernel_test()
    print('PASS: personal origin/target uniqueness; no real source/model read')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        self_test()
    elif '--preflight' in sys.argv:
        try:
            guard()
        except (RuntimeError, AssertionError, FileNotFoundError) as error:
            raise SystemExit(str(error))
        print('PASS: exact520 dev source admission and frozen K840; predictor gate still closed')
    elif '--support' in sys.argv:
        run('--check' in sys.argv)
    else:
        raise SystemExit('use --self-test, --preflight or --support [--check]')
