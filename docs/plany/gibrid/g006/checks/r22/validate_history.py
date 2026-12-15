"""S format and numerical guards only. No loss or comparison calculation."""
from pathlib import Path
from datetime import date
from fractions import Fraction as F
import gzip
import hashlib
import json
import math
import sys
import policies
import contracts

HERE = Path(__file__).resolve().parent
NAMES = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()


def endpoint(parts):
    sign, mantissa, exponent, bits = parts
    assert bits >= 0
    return F((-1) ** sign * mantissa) * F(2) ** exponent


def load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def block(path):
    manifest = json.loads(path.read_text())
    pieces = path.stem.split('_')
    branch, name = pieces[-2:]
    gate = json.loads((HERE / 'HISTORY_SYNTHETIC_GATE.json').read_text())
    assert all(gate['code_sha256'][name] == digest for name, digest in manifest['code_sha256'].items())
    content = {}
    for kind in ['issuance', 'labels', 'parameters', 'geometry', 'residuals']:
        filename = f'{kind}_{branch}_{name}.jsonl.gz'
        signed = manifest['files'][filename]
        raw = path.parent / filename
        assert hashlib.sha256(raw.read_bytes()).hexdigest() == signed['sha256']
        content[kind] = load(raw)
        assert len(content[kind]) == signed['rows']
    issues, labels = content['issuance'], content['labels']
    keys = lambda rows: [(r['branch'], r['block'], r['s'], r['ticker']) for r in rows]
    ik, lk = keys(issues), keys(labels)
    assert len(set(ik)) == len(ik) and len(set(lk)) == len(lk)
    assert set(ik) == set(lk)
    assert ik == sorted(ik)
    expected_days = (date.fromisoformat(manifest['stop']) - date.fromisoformat(manifest['cut'])).days
    assert len(ik) == 17 * expected_days == manifest['counts']['issuance']
    assert len(lk) == manifest['counts']['labels']
    by_day, by_key = {}, {key: r for key, r in zip(ik, issues)}
    for r in issues:
        assert r['branch'] == branch and r['block'] == name
        assert manifest['cut'] <= r['s'] < manifest['stop']
        assert r['source_cut'] == manifest['cut']
        assert r['target_idx'] == r['u'] + 23 and r['u'] >= 0
        assert not {'v', 'Y', 'R', 'P', 'future_donor_mask'} & set(r)
        assert set(r['pi']) == set(policies.MENU)
        for field in ['B', 'X', 'mu_old']:
            value = float.fromhex(r[field])
            assert math.isfinite(value) and value >= 0
        assert float.fromhex(r['B']) > 0 and float.fromhex(r['X']) > 0
        assert r['pi']['B'] == (0.).hex() and r['pi']['X'] == (1.).hex() and r['pi']['Q0'] == (.5).hex()
        for value in r['pi'].values():
            assert 0 <= float.fromhex(value) <= 1
        for flag, menu in [('ready_D', ['D', 'C', 'DC', 'DN']), ('ready_U', ['U', 'UP', 'UV', 'UC', 'UN']), ('ready_S', ['S', 'SM', 'SF', 'SG', 'SN'])]:
            assert type(r[flag]) is bool
            if not r[flag]:
                assert all(r['pi'][p] == (.5).hex() for p in menu)
        by_day.setdefault(r['s'], []).append(r)
    for rows in by_day.values():
        assert [r['ticker'] for r in rows] == NAMES
        assert all(len({r[flag] for r in rows}) == 1 for flag in ['ready_D', 'ready_U', 'ready_S'])
    status = {name: 0 for name in ['valid_positive', 'valid_zero', 'invalid', 'unresolved']}
    for key, r in zip(lk, labels):
        assert r['target_idx'] == by_key[key]['target_idx']
        assert r['reason'] in status
        status[r['reason']] += 1
        assert type(r['R']) is bool and type(r['P']) is bool
        if r['reason'] == 'unresolved':
            assert r['v'] is r['received'] is r['Y'] is None
            assert not r['R'] and not r['P']
        elif r['reason'] == 'invalid':
            assert not r['R'] and not r['P']
            assert r['s'] < r['v'] < r['received'] <= manifest['stop']
        else:
            assert r['R'] and r['P'] == (r['reason'] == 'valid_positive')
            assert r['s'] < r['v'] < r['received'] <= manifest['stop']
            if r['R']:
                y = float.fromhex(r['Y'])
                assert math.isfinite(y) and y >= 0
                assert r['v'] < manifest['stop'] and r['P'] == (y > 0)
    geometry = {(r['s'], r['policy']): r for r in content['geometry']}
    for row in content['residuals']:
        g = geometry[(row['s'], row['policy'])]
        for label in ['ideal', 'saved', 'complement']:
            if row[label] is None:
                assert g['rank'] == g['precision'] == 0
                assert all(r['pi'][row['policy']] == (.5).hex() for r in by_day[row['s']])
            else:
                assert len(row[label]) == 5
                for pair in row[label]:
                    assert endpoint(pair[1]) <= F(1, 10 ** 12)
    return dict(branch=branch, block=name, issuance=len(issues), labels=len(labels), statuses=status,
                guarantee_rows=len(content['residuals']), numerical_evaluation_profiles=0)


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    assert HERE in root.parents
    paths = sorted(root.glob('*/BLOCK_MANIFEST_*.json'))
    results = [block(path) for path in paths]
    if '--complete' in sys.argv:
        assert (root / 'FROZEN_OWN.json').exists() and len(results) == 18
        assert sum(r['issuance'] for r in results) == 37264
        expected = {(r['branch'], r['block']): (r['cut'], r['stop']) for r in contracts.blocks()}
        observed = {}
        for path in paths:
            data = json.loads(path.read_text())
            branch, block_name = path.stem.split('_')[-2:]
            observed[(branch, block_name)] = (data['cut'], data['stop'])
        assert observed == expected
        for branch in ['E2016', 'E2018']:
            data = json.loads((root / branch / 'MANIFEST.json').read_text())
            assert data['evaluations'] == 0
            assert data['format_contract_sha256'] == json.loads((HERE / 'HISTORY_SYNTHETIC_GATE.json').read_text())['document_sha256']['R22_S_FORMAT.md']
    print(json.dumps({'status': 'PASS_S_FORMAT_ONLY', 'blocks': results, 'E_openings': 0}, indent=2))
