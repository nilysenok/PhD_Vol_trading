"""Validate only explicitly artificial sequential streams, never market rows."""
from pathlib import Path
from datetime import date, timedelta
from fractions import Fraction as F
import gzip
import hashlib
import json
import math
import sys
import traceback
import policies

HERE = Path(__file__).resolve().parent
NAMES = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()


def fraction_endpoint(point):
    sign, mantissa, exponent, bits = point
    assert bits >= 0
    return F((-1) ** sign * mantissa) * F(2) ** exponent


def check(directory):
    directory = Path(directory).resolve()
    assert HERE in directory.parents
    manifest = json.loads((directory / 'MANIFEST.json').read_text())
    assert manifest['status'] == 'SYNTHETIC_ONLY'
    assert manifest['actual_history_reads'] == manifest['evaluations'] == 0
    assert len(manifest['code_sha256']) == 9
    assert 'block_counts' in manifest, 'missing per-block counters'
    assert manifest['read_last'] < manifest['stop']
    groups = {}
    for block in ['2015Q1', '2015Q2']:
        data = {}
        for kind in ['issuance', 'labels', 'parameters', 'geometry', 'residuals']:
            name = f'{kind}_E2016_{block}.jsonl.gz'
            assert name in manifest['files'], 'missing empty/nonempty stream: ' + name
            raw = (directory / name).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == manifest['files'][name]['sha256']
            with gzip.open(directory / name, 'rt', encoding='utf-8') as stream:
                rows = [json.loads(line) for line in stream]
            assert len(rows) == manifest['files'][name]['rows']
            data[kind] = rows
        issue, labels = data['issuance'], data['labels']
        keys = lambda rows: [(r['branch'], r['block'], r['s'], r['ticker']) for r in rows]
        ik, lk = keys(issue), keys(labels)
        assert len(set(ik)) == len(ik) and len(set(lk)) == len(lk)
        assert set(ik) == set(lk)
        assert ik == sorted(ik, key=lambda x: (x[2], x[3]))
        days = sorted({row['s'] for row in issue})
        for day in days:
            assert [r['ticker'] for r in issue if r['s'] == day] == NAMES
        bounds = manifest['block_boundaries'][block]
        for row in issue:
            assert row['branch'] == 'E2016' and row['block'] == block
            assert bounds['cut'] <= row['s'] < min(bounds['stop'], manifest['stop'])
            assert row['source_cut'] == bounds['cut']
            assert row['target_idx'] == row['u'] + 23
            assert not {'v', 'Y', 'R', 'P', 'future_donor_mask'} & set(row)
            assert set(row['pi']) == set(policies.MENU)
            for k in ['B', 'X', 'mu_old']:
                value = float.fromhex(row[k])
                assert value >= 0 and math.isfinite(value)
            assert float.fromhex(row['B']) > 0 and float.fromhex(row['X']) > 0
            assert row['pi']['B'] == 0..hex() and row['pi']['X'] == 1..hex() and row['pi']['Q0'] == .5.hex()
            for value in row['pi'].values():
                assert 0 <= float.fromhex(value) <= 1
            for flag, names in [('ready_D', ['D', 'C', 'DC', 'DN']), ('ready_U', ['U', 'UP', 'UV', 'UC', 'UN']), ('ready_S', ['S', 'SM', 'SF', 'SG', 'SN'])]:
                assert type(row[flag]) is bool
                if not row[flag]:
                    assert all(row['pi'][name] == .5.hex() for name in names)
        statuses = dict(valid_positive=0, valid_zero=0, invalid=0, unresolved=0)
        for row in labels:
            assert row['reason'] in statuses
            statuses[row['reason']] += 1
            if row['reason'] == 'unresolved':
                assert row['v'] is row['Y'] is row['received'] is None
                assert row['R'] is row['P'] is False
            else:
                assert row['v'] < row['received']
                if row['R']:
                    y = float.fromhex(row['Y'])
                    assert math.isfinite(y) and y >= 0
                    assert row['P'] == (y > 0)
                    assert row['v'] < bounds['stop']
        for row in data['residuals']:
            for label in ['ideal', 'saved', 'complement']:
                assert len(row[label]) == 5
                for pair in row[label]:
                    assert fraction_endpoint(pair[1]) <= F(1, 10 ** 12)
        assert manifest['block_counts'][block]['issuance'] == len(issue)
        assert manifest['block_counts'][block]['labels'] == len(labels)
        groups[block] = dict(issuance=len(issue), labels=len(labels), statuses=statuses,
                             geometry=len(data['geometry']), residuals=len(data['residuals']))
    expected_days = (date.fromisoformat(manifest['stop']) - date.fromisoformat(manifest['first'])).days
    assert sum(x['issuance'] for x in groups.values()) == 17 * expected_days == manifest['count']['issuance']
    assert manifest['count']['active_D'] > 0 and manifest['count']['active_S'] > 0
    print(json.dumps({'status': 'PASS_SYNTHETIC_FORMAT', 'blocks': groups, 'real_evaluations': 0}, indent=2))
    return groups


if __name__ == '__main__':
    check(sys.argv[1])
