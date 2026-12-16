"""K838 target-native conditional means on the immutable K834 geometry."""
import json
import subprocess
import sys
from hashlib import sha256
import numpy as np
import pandas as pd
from .screen591 import ROOT
from .screen831 import save_npz
from . import queue831 as r

DIR = ROOT / 'early_835'


def response(old_ratio, old_b, parent):
    value = old_ratio * old_b / parent
    assert np.isfinite(value).all() and (value > 0).all()
    return value


def self_test():
    r.self_test()
    a = r.shape(np.ones((30, 22)))
    z = np.zeros((30, 3))
    parent = np.array([.5, 2.])
    ratio = response(np.ones(30) / 3., np.full(30, 3.), np.ones(30))
    output, stats = r.issue(a, a[:2], z, z[:2], ratio, np.arange(30), parent,
                            parent, np.ones(2, bool))
    np.testing.assert_allclose(output, np.broadcast_to(parent, (4, 2)), atol=1.e-14)
    ratio2 = response(np.ones(30) / 30., np.full(30, 30.), np.ones(30))
    np.testing.assert_allclose(ratio, ratio2, atol=1.e-15)
    y = np.array([[2., 3., 4.], [3., 4., 5.]])
    b = np.ones_like(y) * 2
    lj = np.ones_like(y)
    native = response(y / b, b, lj)
    lj[:, 0] *= 10
    changed = response(y / b, b, lj)
    np.testing.assert_array_equal(native[:, 1:], changed[:, 1:])
    np.testing.assert_allclose(native[:, 0] / 10, changed[:, 0])
    assert stats[:, 7].all()
    print('PASS: native anchor, neutral response, B invariance, horizon isolation')


def run(check):
    repo = ROOT.parents[2]
    card = ROOT / 'kartochki/K838_krug835.md'
    assert subprocess.check_output(['git', 'show', 'HEAD:' + str(card.relative_to(repo))], cwd=repo) == card.read_bytes()
    for path in ('review_831/validation.json', 'review_831/input_validation.json',
                 'revision_831/anchor_audit.json'):
        assert json.loads((ROOT / path).read_text())['passed']
    if not check:
        DIR.mkdir(exist_ok=True)
        assert not list(DIR.glob('*'))
    people, support, manifest = [], [], {}
    for path in sorted((ROOT / 'early_831').glob('*.npz')):
        tag, block, h = path.stem.split('_')
        h = int(h)
        z = (1, 5, 22).index(h)
        key = dict(branch=tag, block=block, h=h)
        with np.load(path) as a, np.load(ROOT / 'early_828' / f'{tag}_{block}_{h}_Q.npz') as old:
            arrays = {name: a[name].copy() for name in a.files if name not in ('forecasts', 'stats')}
            ratio = response(a['train_r'], a['train_B'], a['train_LJ'])
            np.testing.assert_allclose(ratio, old['r'], rtol=2.e-14, atol=1.e-15)
            np.testing.assert_array_equal(a['train_z'], old['x'])
            np.testing.assert_array_equal(a['train_i'], old['i'])
            np.testing.assert_array_equal(a['train_v'][:, z], old['v'])
            cut = np.datetime64(pd.Period(block, freq='Q' if 'Q' in block else 'Y').start_time, 'D')
            assert (a['train_v'][:, 2] < cut).all()
            output = np.broadcast_to(a['query_LJ'], a['forecasts'].shape).copy()
            stats = np.zeros_like(a['stats'])
            for j, name in enumerate(a['names']):
                take = (a['train_i'] == j) & a['train_pathvalid']
                output[:, :, j], stats[:, j] = r.issue(
                    a['train_a'][take], a['query_a'][:, j], a['train_z'][take], a['query_z'][:, j],
                    ratio[take], a['train_v'][take, z], a['query_LJ'][:, j],
                    a['query_LJ'][:, j], a['query_valid'][:, j])
                cf = abs(np.log(output[1, :, j] / output[0, :, j])) > 1.e-12
                fs = abs(np.log(output[1, :, j] / output[2, :, j])) > 1.e-12
                ready = stats[:, j, 7] == 1
                people.append(dict(**key, ticker=name, rows=int(take.sum()),
                    original_rows=int((a['train_i'] == j).sum()),
                    unavailable_paths=int(((a['train_i'] == j) & ~a['train_pathvalid']).sum()),
                    supported=int(ready.sum()), different_CF=int(cf.sum()), different_FS=int(fs.sum()),
                    active=int(ready.sum() >= 22 and cf.sum() >= 22 and fs.sum() >= 22)))
            np.testing.assert_array_equal(stats[:, :, :8], a['stats'][:, :, :8])
            arrays.update(train_r=ratio, train_r_source_Y_over_B=a['train_r'],
                          target_anchor=np.array(f'L_J_h{h}'),
                          source_831_sha256=np.array(sha256(path.read_bytes()).hexdigest()),
                          forecasts=output, stats=stats)
            count = sum(row['active'] for row in people[-17:])
            support.append(dict(**key, active_names=count, active=int(count >= 9), pairs=len(ratio)))
            manifest[path.stem] = save_npz(DIR / path.name, arrays, check)
        print(tag, block, h, count, flush=True)
    table = pd.DataFrame(support)
    gates = []
    for (tag, h), group in table.groupby(['branch', 'h']):
        q = group.block.str.contains('Q')
        wins, outer = int(group.loc[q, 'active'].sum()), int(group.loc[~q, 'active'].item())
        gates.append(dict(branch=tag, h=h, quarters=wins, total_quarters=int(q.sum()), outer=outer,
                          passed=int(wins * 4 >= int(q.sum()) * 3 and outer)))
    payload = {'support.csv': table.to_csv(index=False).encode(),
               'personal.csv': pd.DataFrame(people).to_csv(index=False).encode(),
               'gate.csv': pd.DataFrame(gates).to_csv(index=False).encode(),
               'manifest.json': json.dumps(manifest, sort_keys=True, indent=2).encode()}
    for name, value in payload.items():
        path = DIR / name
        if check:
            assert path.read_bytes() == value, path
        else:
            with path.open('xb') as stream:
                stream.write(value)
    print('SUPPORT', sum(g['passed'] for g in gates), '/6; native anchors; no current losses')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        self_test()
    elif '--support' in sys.argv:
        run('--check' in sys.argv)
    else:
        raise SystemExit('use --self-test or --support [--check]')
