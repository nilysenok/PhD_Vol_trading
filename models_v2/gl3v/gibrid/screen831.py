"""K834 support-only signed inputs; no access to full/2019/OOS or current losses."""
import io
import json
import subprocess
import sys
from hashlib import sha256
import numpy as np
import pandas as pd
from .screen591 import ROOT
from .screen777 import inputs, blocks, cache621
from .screen820 import recover
from . import pair591 as p, queue815 as grid, queue820 as prior, queue821 as old
from . import queue746 as train, queue831 as r

DIR = ROOT / 'early_831'


def paths(frame, dates, names):
    a = np.zeros((len(dates), 17, 22))
    valid = np.zeros((len(dates), 17), bool)
    reason = np.zeros((len(dates), 17), np.int8)
    for j, name in enumerate(names):
        rows = frame[frame.ticker == name]
        d = rows.date.to_numpy('datetime64[D]')
        y = rows.rv.to_numpy(float)
        for k, s in enumerate(dates):
            end = d.searchsorted(s)
            if end < 22:
                reason[k, j] = 1
                continue
            days = d[end - 22:end]
            value = y[end - 22:end]
            assert (days < s).all()
            if not np.isfinite(value).all():
                reason[k, j] = 2
                continue
            if not (value > 0).all():
                reason[k, j] = 3
                continue
            if name == 'IRAO' and (days == np.datetime64('2015-01-20')).any():
                reason[k, j] = 4
                continue
            a[k, j] = r.shape(value)
            valid[k, j] = True
    return a, valid, reason


def save_npz(path, arrays, check):
    if check:
        previous = np.load(path)
        assert set(previous.files) == set(arrays), path
        for key, value in arrays.items():
            np.testing.assert_array_equal(previous[key], value, err_msg=f'{path}:{key}')
    else:
        with path.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
    description = {}
    for key, value in sorted(arrays.items()):
        a = np.asarray(value)
        description[key] = dict(shape=list(a.shape), dtype=str(a.dtype),
                                sha256=sha256(a.tobytes()).hexdigest())
    return description


def branch(tag, year, book, support, people, manifest, check):
    frame, names, dates, _, _ = inputs(tag, year)
    all_a, path_valid, path_reason = paths(frame, dates, names)
    past, ratios, base_rows, parent_rows = [], [], [], []
    for block in blocks(year):
        b = str(block)
        cut, end = np.datetime64(block.start_time, 'D'), np.datetime64(block.end_time, 'D')
        at = np.flatnonzero((dates >= cut) & (dates <= end))
        s = dates[at]
        panel = frame[frame.date <= pd.Timestamp(end)]
        bases = [book[tag, b, h] for h in prior.H]
        raw, codes = prior.build(panel, names, s, grid.history(panel, names, s)[-1].sum(-1) >= 9)
        ok = codes[:, :, 30] == 1
        prepared = old.observations(past, cut, raw, ok)
        current_z = prepared[2]
        if past:
            ds, v, idx, _, _ = map(np.concatenate, zip(*past))
            design = prepared[-1][3].clip(-1, 1)
            positions = dates.searchsorted(ds)
            assert (dates[positions] == ds).all()
            a = all_a[positions, idx]
            train_pathvalid = path_valid[positions, idx]
            train_pathreason = path_reason[positions, idx]
            ratio = np.concatenate(ratios)
            train_b = np.concatenate(base_rows)
            train_lj = np.concatenate(parent_rows)
            assert ((ds < v[:, 0]) & (v[:, 0] < v[:, 1]) & (v[:, 1] < v[:, 2])
                    & (v[:, 2] < cut)).all()
        else:
            ds = np.empty(0, dtype='datetime64[D]')
            v = np.empty((0, 3), dtype='datetime64[D]')
            idx = np.empty(0, int)
            design = np.empty((0, 3))
            a = np.empty((0, 22))
            train_pathvalid = np.empty(0, bool)
            train_pathreason = np.empty(0, np.int8)
            ratio = train_b = train_lj = np.empty((0, 3))
        for z, h in enumerate(prior.H):
            archive = np.load(ROOT / 'early_828' / f'{tag}_{b}_{h}_Q.npz')
            np.testing.assert_array_equal(archive['x'], design)
            np.testing.assert_array_equal(archive['i'], idx)
            np.testing.assert_array_equal(archive['v'], v[:, z])
            active = archive['active']
            old_issue = np.load(ROOT / 'early_828' / f'issue_{tag}_{b}_{h}.npz')
            np.testing.assert_array_equal(old_issue['x'], current_z)
            np.testing.assert_array_equal(old_issue['f'], bases[z]['L_J'])
            valid = path_valid[at] & ok & active
            output = np.broadcast_to(bases[z]['L_J'], (4, len(s), 17)).copy()
            stat = np.zeros((len(s), 17, 9))
            for j, name in enumerate(names):
                take = (idx == j) & train_pathvalid
                assert len(np.unique(ds[take])) == int(take.sum())
                assert len(np.unique(v[take, z])) == int(take.sum())
                output[:, :, j], stat[:, j] = r.issue(
                    a[take], all_a[at, j], design[take], current_z[:, j],
                    ratio[take, z], v[take, z], bases[z]['B'][:, j],
                    bases[z]['L_J'][:, j], valid[:, j])
                cf = abs(np.log(output[1, :, j] / output[0, :, j])) > 1.e-12
                fs = abs(np.log(output[1, :, j] / output[2, :, j])) > 1.e-12
                ready = stat[:, j, 7] == 1
                row = dict(branch=tag, block=b, h=h, ticker=name, rows=int(take.sum()),
                           original_rows=int((idx == j).sum()), unavailable_paths=int(((idx == j) & ~train_pathvalid).sum()),
                           target_dates=len(np.unique(v[take, z])), supported=int(ready.sum()),
                           different_CF=int(cf.sum()), different_FS=int(fs.sum()),
                           active=int(ready.sum() >= 22 and cf.sum() >= 22 and fs.sum() >= 22))
                people.append(row)
            count = sum(x['active'] for x in people[-17:])
            support.append(dict(branch=tag, block=b, h=h, active_names=count, active=int(count >= 9),
                                pairs=len(idx), last=str(v[:, 2].max()) if len(idx) else ''))
            arrays = dict(names=np.array(names), train_s=ds, train_v=v, train_i=idx,
                          train_z=design, train_a=a, train_pathvalid=train_pathvalid,
                          train_pathreason=train_pathreason, train_r=ratio[:, z],
                          train_B=train_b[:, z], train_LJ=train_lj[:, z],
                          query_s=s, query_z=current_z, query_a=all_a[at],
                          query_valid=valid, query_pathreason=path_reason[at],
                          query_B=bases[z]['B'], query_LJ=bases[z]['L_J'],
                          forecasts=output, stats=stat)
            manifest[f'{tag}_{b}_{h}'] = save_npz(DIR / f'{tag}_{b}_{h}.npz', arrays, check)
        for point in (at[0], at[-1]):
            small, small_valid, small_reason = paths(frame[frame.date < pd.Timestamp(dates[point])],
                                       dates[point:point + 1], names)
            np.testing.assert_array_equal(small[0], all_a[point])
            np.testing.assert_array_equal(small_valid[0], path_valid[point])
            np.testing.assert_array_equal(small_reason[0], path_reason[point])
        if b != str(year):
            labels = [p.labels(panel, s, names, h) for h in prior.H]
            mask = ok & np.logical_and.reduce([train.trainmask(names, *label) for label in labels])
            d, i = np.where(mask)
            dates_v = np.column_stack([label[1][mask] for label in labels])
            rho = np.column_stack([label[0][mask] / base['L_J'][mask]
                                   for label, base in zip(labels, bases)])
            past.append((s[d], dates_v, i, raw[mask], rho))
            ratios.append(np.column_stack([label[0][mask] / base['B'][mask]
                                           for label, base in zip(labels, bases)]))
            base_rows.append(np.column_stack([base['B'][mask] for base in bases]))
            parent_rows.append(np.column_stack([base['L_J'][mask] for base in bases]))
        print(tag, b, 'support', support[-1]['active_names'], flush=True)


def run(check):
    repo = ROOT.parents[2]
    assert repo.name == 'PhD_Vol_trading_gl3v_gibrid'
    assert subprocess.check_output(['git', 'branch', '--show-current'], cwd=repo).strip() == b'gl3-v-gibrid'
    card = ROOT / 'kartochki/K834_krug831.md'
    committed = subprocess.check_output(['git', 'show', 'HEAD:' + str(card.relative_to(repo))], cwd=repo)
    assert card.read_bytes() == committed, 'card must be committed before support'
    if not check:
        DIR.mkdir(exist_ok=True)
        assert not list(DIR.glob('*')), 'append-only support export'
    book, _ = recover()
    support, people, manifest = [], [], {}
    for tag, year in cache621.ENDS.items():
        branch(tag, year, book, support, people, manifest, check)
    support = pd.DataFrame(support)
    gates = []
    for (tag, h), group in support.groupby(['branch', 'h']):
        q = group.block.str.contains('Q')
        wins, outer = int(group.loc[q, 'active'].sum()), int(group.loc[~q, 'active'].item())
        gates.append(dict(branch=tag, h=h, quarters=wins, total_quarters=int(q.sum()), outer=outer,
                          passed=int(wins * 4 >= int(q.sum()) * 3 and outer)))
    payload = {'support.csv': support.to_csv(index=False).encode(),
               'personal.csv': pd.DataFrame(people).to_csv(index=False).encode(),
               'gate.csv': pd.DataFrame(gates).to_csv(index=False).encode(),
               'manifest.json': json.dumps(manifest, sort_keys=True, indent=2).encode()}
    for name, value in payload.items():
        path = DIR / name
        if check:
            assert path.read_bytes() == value, name
        else:
            with path.open('xb') as stream:
                stream.write(value)
    print('SUPPORT', sum(g['passed'] for g in gates), '/6; no current losses read')


if __name__ == '__main__':
    if '--support' not in sys.argv:
        raise SystemExit('support-only; use --support [--check]')
    run('--check' in sys.argv)
