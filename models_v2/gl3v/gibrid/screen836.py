"""K839 expanding causal nuisance snapshots and native ordinary precontrol."""
import json
import subprocess
import sys
from hashlib import sha256
import numpy as np
import pandas as pd
from .screen591 import ROOT
from .screen777 import blocks
from .screen831 import save_npz
from . import warm836 as warm, queue836 as r, ordinary836 as solver

DIR = ROOT / 'early_836'


def history_view(history, origin, person, hindex):
    if not len(origin):
        return dict(H=np.empty((5, 0)), known=np.empty(0, bool), c=np.empty((0, 4)),
                    q=np.empty(0), cut=np.empty(0, dtype='datetime64[D]'),
                    bank_hash=np.empty(0, dtype='U64'), capture=np.empty(0, dtype='U14'))
    s = np.concatenate([a['s'] for a in history])
    assert len(np.unique(s)) == len(s)
    at = np.searchsorted(s, origin)
    np.testing.assert_array_equal(s[at], origin)
    H = np.concatenate([a['H'] for a in history], axis=1)
    known = np.concatenate([a['known'] for a in history])
    return dict(H=H[:, at, person, hindex], known=known[at, person],
                c=np.concatenate([a['c'] for a in history])[at],
                q=np.concatenate([a['q'] for a in history])[at],
                cut=np.concatenate([a['cut'] for a in history])[at],
                bank_hash=np.concatenate([a['bank_hash'] for a in history])[at],
                capture=np.concatenate([a['capture'] for a in history])[at])


def native(tag, block, h, H, stats, query, history, people, support, check):
    z = (1, 5, 22).index(h)
    oldpath = ROOT / 'early_835' / f'{tag}_{block}_{h}.npz'
    with np.load(oldpath) as old:
        assert old['target_anchor'].item() == f'L_J_h{h}'
        np.testing.assert_array_equal(old['query_s'], query['s'])
        np.testing.assert_array_equal(old['names'], query['names'])
        np.testing.assert_allclose(old['query_B'], query['B'], rtol=1.e-14, atol=1.e-18)
        origin, person = old['train_s'], old['train_i']
        past = history_view(history, origin, person, z)
        select = old['train_pathvalid'] & past['known']
        selected = np.flatnonzero(select)
        train_i = person[select]
        native_h = past['H'][:, select]
        raw = r.raw_features(native_h, old['train_LJ'][select], past['c'][select], past['q'][select])
        rho = old['train_r'][select]
        cut = np.datetime64(pd.Period(block, freq='Q' if 'Q' in block else 'Y').start_time, 'D')
        assert (old['train_v'][:, 2] < cut).all()
        for field in ('cut',):
            assert (past[field] <= origin).all()
        known_h = stats[:, :, 12] == 1
        current_raw = np.full((len(query['s']), 17, 10), np.nan)
        for j in range(17):
            known = known_h[:, j]
            current_raw[known, j] = r.raw_features(H[:, known, j, z],
                old['query_LJ'][known, j], query['c'][known], query['q'][known])
        X = np.zeros((len(selected), 14))
        X[:, 0] = 1.
        X[:, 1:4] = old['train_z'][select]
        now_X = np.zeros((len(query['s']), 17, 14))
        now_X[:, :, 0] = 1.
        now_X[:, :, 1:4] = old['query_z']
        beta = np.zeros((6, 17, 14))
        fitted = np.zeros((6, 17), bool)
        cert = np.full((6, 17, 4), np.nan)
        centers, scales, ranges = [np.zeros((17, 10)) for _ in range(3)]
        eligible = np.zeros(17, bool)
        span = np.zeros((17, 2))
        forecasts = np.broadcast_to(old['query_LJ'], (6, *old['query_LJ'].shape)).copy()
        common = np.zeros(old['query_LJ'].shape, bool)
        for j, name in enumerate(query['names']):
            take = train_i == j
            assert len(np.unique(old['train_v'][select][take, z])) == int(take.sum())
            known = known_h[:, j]
            tx, qx, mu, scale, raw_range = r.normalize(raw[take], current_raw[known, j])
            X[take, 4:] = tx
            now_X[known, j, 4:] = qx
            centers[j], scales[j], ranges[j] = mu, scale, raw_range
            residual, rank = r.source_residual(X[take])
            span[j] = residual, rank
            eligible[j] = take.sum() >= 22 and residual > 1.e-10
            common[:, j] = known_h[:, j] & old['query_valid'][:, j] & eligible[j]
            if eligible[j]:
                for k, rule in enumerate(r.FINAL):
                    cols = r.SETS[rule]
                    answer, evidence = solver.fit(np.ascontiguousarray(X[take][:, cols]), rho[take])
                    beta[k, j, cols] = answer
                    fitted[k, j] = True
                    cert[k, j] = [evidence[x] for x in ('loss_raw', 'loss_delta', 'gradnorm', 'iterations')]
                    shift = solver.linear(now_X[:, j, cols], answer)
                    forecasts[k, common[:, j], j] = old['query_LJ'][common[:, j], j] * np.exp(
                        np.clip(shift[common[:, j]], -.5, .5))
            distinct = {}
            for k, label in [(1, 'VA'), (3, 'VM'), (4, 'VQ'), (5, 'VK')]:
                distinct[label] = int((abs(np.log(forecasts[2, :, j] / forecasts[k, :, j])) > 1.e-12).sum())
            active = bool(eligible[j] and common[:, j].sum() >= 22 and min(distinct.values()) >= 22)
            people.append(dict(branch=tag, block=block, h=h, ticker=name, original_rows=int((person == j).sum()),
                rows=int(take.sum()), source_eligible=int(eligible[j]), span_residual=residual, rank_A=rank,
                supported=int(common[:, j].sum()), native_captures=len(np.unique(past['capture'][select][take])),
                raw_V_range=float(np.ptp(raw[take, 2])) if take.any() else 0.,
                divisor_V=float(scale[2]), divisor_M=float(scale[3]), **distinct, active=int(active)))
        assert np.isfinite(forecasts).all() and (forecasts > 0).all()
        assert abs(np.log(forecasts / old['query_LJ'])).max(initial=0.) <= .5 + 1.e-12
        for k, cols in enumerate(r.ACTIVE):
            assert (beta[k, :, ~cols] == 0).all()
        count = sum(row['active'] for row in people[-17:])
        support.append(dict(branch=tag, block=block, h=h, active_names=count, active=int(count >= 9),
                            rows=len(selected), bank_cut=str(cut)))
        arrays = dict(names=query['names'], h=np.array(h), original_s=origin, original_v=old['train_v'],
            original_i=person, original_Hknown=past['known'], train_original_mask=select,
            train_s=origin[select], train_v=old['train_v'][select], train_i=train_i,
            train_parent_LJ=old['train_LJ'][select], train_rho=rho,
            train_Y=rho * old['train_LJ'][select], historical_H=native_h,
            historical_c=past['c'][select], historical_q=past['q'][select],
            historical_bank_cut=past['cut'][select], historical_bank_hash=past['bank_hash'][select],
            raw_train=raw, raw_query=current_raw, query_X_placeholder_on_unknown=np.array(True),
            normalizer_center=centers,
            normalizer_scale=scales, normalizer_range=ranges, train_X=X, query_X=now_X,
            query_s=query['s'], query_parent_LJ=old['query_LJ'], query_native_valid=old['query_valid'],
            query_Hknown=known_h, query_common_known=common,
            source_eligible=eligible, source_span=span, active_columns=r.ACTIVE,
            beta=beta, fitted=fitted, certificates=cert, forecasts=forecasts,
            source_835_sha256=np.array(sha256(oldpath.read_bytes()).hexdigest()))
        return save_npz(DIR / f'{tag}_{block}_{h}.npz', arrays, check)


def branch(tag, year, q0, out, check):
    history = []
    for block in blocks(year):
        b = str(block)
        cut = np.datetime64(block.start_time, 'D')
        with np.load(ROOT / 'early_835' / f'{tag}_{b}_1.npz') as first:
            s = first['query_s']
        bank = warm.bank(tag, cut)
        query = warm.query(tag, s)
        H, mu, stats = r.first_stage(bank, query, q0)
        out['manifest'][f'bank_{tag}_{b}'] = save_npz(DIR / f'bank_{tag}_{b}.npz', bank, check)
        out['manifest'][f'query_{tag}_{b}'] = save_npz(DIR / f'query_{tag}_{b}.npz', query, check)
        nuisance = dict(s=s, H=H, mu=mu, stats=stats, q0=np.array(q0),
                        bank_cut=cut, bank_hash=np.array(bank['bank_hash']))
        out['manifest'][f'nuisance_{tag}_{b}'] = save_npz(DIR / f'nuisance_{tag}_{b}.npz', nuisance, check)
        for h in (1, 5, 22):
            out['manifest'][f'{tag}_{b}_{h}'] = native(tag, b, h, H, stats, query, history,
                                                      out['people'], out['support'], check)
        if 'Q' in b:
            history.append(dict(s=s, H=H, known=stats[:, :, 12] == 1, c=query['c'], q=query['q'],
                capture=query['source_capture_utc'], cut=np.full(len(s), cut),
                bank_hash=np.full(len(s), bank['bank_hash'], dtype='U64')))
        out['banks'].append(dict(branch=tag, block=b, cut=str(cut), rows=len(bank['s']),
            captures=len(np.unique(bank['source_capture_utc'])), levels=len(np.unique(bank['source_level'])),
            query_captures=len(np.unique(query['source_capture_utc'])),
            max_age=float(np.nanmax(query['source_row_age_days'])), q0=q0,
            bank_hash=bank['bank_hash']))
        print(tag, b, 'bank', len(bank['s']), 'source names', out['support'][-1]['active_names'], flush=True)


def preflight(check):
    repo = ROOT.parents[2]
    assert repo.name == 'PhD_Vol_trading_gl3v_gibrid'
    assert subprocess.check_output(['git', 'branch', '--show-current'], cwd=repo).strip() == b'gl3-v-gibrid'
    for rel in ('kartochki/K839_krug836.md', 'review_836/CRITIQUE.md'):
        path = ROOT / rel
        assert subprocess.check_output(['git', 'show', 'HEAD:' + str(path.relative_to(repo))], cwd=repo) == path.read_bytes()
    for rel in ('NARROW_VERDICT.md', 'SOURCE_EXTENSION_WARMUP.md'):
        assert (ROOT / 'source_pit_835_review' / rel).is_file()
    if not check:
        DIR.mkdir(exist_ok=True)
        assert not list(DIR.glob('*')), 'append-only signed export'


def run(check):
    preflight(check)
    initial = warm.bank('full', '2015-01-01')
    assert len(initial['s']) == 83 and len(np.unique(initial['source_level'])) == 3
    q0 = float(np.median(initial['q']))
    out = dict(people=[], support=[], banks=[], manifest={})
    for tag, year in [('full', 2016), ('T2019', 2018)]:
        branch(tag, year, q0, out, check)
    table = pd.DataFrame(out['support'])
    gates = []
    for (tag, h), group in table.groupby(['branch', 'h']):
        quarter = group.block.str.contains('Q')
        wins, outer = int(group.loc[quarter, 'active'].sum()), int(group.loc[~quarter, 'active'].item())
        gates.append(dict(branch=tag, h=h, quarters=wins, total_quarters=int(quarter.sum()), outer=outer,
                          passed=int(wins * 4 >= int(quarter.sum()) * 3 and outer)))
    payload = {'personal.csv': pd.DataFrame(out['people']).to_csv(index=False).encode(),
               'support.csv': table.to_csv(index=False).encode(),
               'banks.csv': pd.DataFrame(out['banks']).to_csv(index=False).encode(),
               'gate.csv': pd.DataFrame(gates).to_csv(index=False).encode(),
               'manifest.json': json.dumps(out['manifest'], sort_keys=True, indent=2).encode()}
    for name, value in payload.items():
        path = DIR / name
        if check:
            assert path.read_bytes() == value, path
        else:
            with path.open('xb') as stream:
                stream.write(value)
    print('SUPPORT', sum(g['passed'] for g in gates), '/6; no current target/loss read')


if __name__ == '__main__':
    if '--support' not in sys.argv:
        raise SystemExit('use --support [--check]; support stage never scores current y')
    run('--check' in sys.argv)
