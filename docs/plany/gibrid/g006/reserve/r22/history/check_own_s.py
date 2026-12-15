"""Check only this author's explicitly artificial, completed S streams."""
import gzip
import json
import math
import hashlib
import re
from datetime import date, timedelta
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.path.insert(0,str(HERE.parent/'fast'))
from protocol import POLICIES
from history_flow import block_at
from adapter import NAMES

HERE = Path(__file__).resolve().parent


def check(folder):
    folder = Path(folder).resolve()
    if HERE not in folder.parents:
        raise PermissionError('only own S output folders')
    seal = json.loads((folder/'block_seal.json').read_text())
    if seal.get('synthetic_only') is not False or seal.get('historical_stage') != 'R22_S' or seal.get('E_opened') != 0:
        raise PermissionError('not an own authorized S-only output')
    issuance, labels, by_day = {}, {}, {}
    for entry in seal['streams']:
        kind, branch, block = (entry[k] for k in ('kind', 'branch', 'block'))
        path = folder/f'{kind}_{branch}_{block}.jsonl.gz'
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('physical stream SHA')
        logical = hashlib.sha256()
        count = 0
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                logical.update(line.encode('utf-8'))
                r = json.loads(line); count += 1
                if kind not in ('issuance', 'labels'):
                    continue
                key = tuple(r[k] for k in ('branch', 'block', 's', 'ticker'))
                rows = issuance if kind == 'issuance' else labels
                if key in rows:
                    raise ValueError('duplicate key')
                rows[key] = r
                if kind == 'issuance':
                    if {'Y', 'v', 'R', 'P'} & set(r):
                        raise ValueError('future fields in issuance')
                    day = date.fromisoformat(r['s'])
                    if block_at(day, branch)[0] != block or r['target_idx'] != r['u']+23:
                        raise ValueError('calendar/target mismatch')
                    if r['source_cut'] != (day-timedelta(days=1)).isoformat():
                        raise ValueError('source cut mismatch')
                    if set(r['pi']) != set(POLICIES):
                        raise ValueError('17 policies required')
                    for field in ('B', 'X', 'mu_old'):
                        value = float.fromhex(r[field])
                        if not math.isfinite(value) or value < 0 or (field != 'mu_old' and value == 0):
                            raise ValueError('saved price')
                    p = {k: float.fromhex(v) for k, v in r['pi'].items()}
                    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in p.values()):
                        raise ValueError('probability')
                    if [p[k] for k in ('B', 'X', 'Q0')] != [0., 1., .5]:
                        raise ValueError('pure base menu')
                    groups = {'D': ('D', 'C', 'DC', 'DN'), 'U': ('U', 'UP', 'UV', 'UC', 'UN'),
                              'S': ('S', 'SM', 'SF', 'SG', 'SN')}
                    for channel, rules in groups.items():
                        if type(r['ready_'+channel]) is not bool:
                            raise ValueError('readiness type')
                        if not r['ready_'+channel] and any(p[k] != .5 for k in rules):
                            raise ValueError('cold menu')
                    by_day.setdefault((branch, block, r['s']), []).append(r['ticker'])
        if count != entry['rows']:
            raise ValueError('stream count')
        if logical.hexdigest() != entry['logical_sha256']:
            raise ValueError('logical stream SHA')
    if set(issuance) != set(labels):
        raise ValueError('one label status per issued key required')
    if any(names != list(NAMES) for names in by_day.values()):
        raise ValueError('17 chronological daily names')
    statuses = {}
    for key, r in labels.items():
        if r['target_idx'] != issuance[key]['target_idx']:
            raise ValueError('label join mismatch')
        statuses[r['status']] = statuses.get(r['status'], 0)+1
        if r['status'] == 'unresolved':
            if any(r[k] is not None for k in ('Y', 'v', 'received')) or r['R'] or r['P']:
                raise ValueError('unresolved replaced by value')
        else:
            value = float.fromhex(r['Y'])
            if not (date.fromisoformat(r['s']) < date.fromisoformat(r['v']) < date.fromisoformat(r['received'])):
                raise ValueError('label timing')
            if r['P'] != (r['R'] and value > 0):
                raise ValueError('zero/positive mask')
    missing = [k for k in ('code_version', 'blocks') if k not in seal]
    if not missing:
        if not isinstance(seal['code_version'], str) or re.fullmatch('[a-f0-9]{64}', seal['code_version']) is None:
            raise ValueError('frozen code version')
        for block in seal['blocks']:
            cut, stop = map(date.fromisoformat, (block['cut'], block['stop']))
            if date.fromisoformat(block['source_cut']) >= stop or cut >= stop:
                raise ValueError('block source beyond stop')
            actual = sum(key[:2] == (block['branch'], block['block']) for key in issuance)
            if actual != block['keys'] or not {'counters_at_fit', 'counters_at_end'} <= set(block):
                raise ValueError('block counters')
    return {'status': 'PASS_FORMAT' if not missing else 'STOP_FORMAT_METADATA',
            'issuance': len(issuance), 'days': len(by_day), 'labels': len(labels),
            'label_statuses': statuses, 'missing_seal_fields': missing,
            'artificial_only': False, 'historical_S_opened': 1, 'E_opened': 0}
