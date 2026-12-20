"""Verify the frozen input set and separate order, execution and size effects in S3."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE/'S3'/'series03'
LOG = 'fe87828964c2da0537011a963bd63b49a1d7be39b68cadff7c6e1d6b469f22b7'
SNAPSHOT = '19a0131690c93b4674cb12f17842040653dc945407accd9f383877b12ecb776e'
MAIN = set('108A 108B 108C 116C 134A 134B 134C 135A 135B 136A 136B 136C '
           '137A X1A 138A 138C 139A 139C 147C 171C'.split())
OTHER = set('76A 76B 76C 138B 139B 171A 171B'.split())
SPECIAL_K0 = {'108A1', '108B1', '108C1'}
CHECKS = set('76A2 76B2 76C2 108A0 108B0 108C0 108A1 108B1 108C1 108A2 108B2 108C2 '
             '116F 134G 134J 134F 134H 135G 135H 136H 136G 136J X1H 138H 138G 138J '
             '138A2 138B2 138C2 139H 139G 139J 139F 139E 139L 139A2 139B2 139C2 '
             '171D 171E 171F'.split())
TIMES = ('main', 'entry', 'exit', 'both')
EXPECTED = {(name, t) for name in MAIN | OTHER for t in TIMES} | {
    (name, 'main') for name in CHECKS}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pins(files):
    seen = set()
    for name, pin in files.items():
        path = (BASE/name).resolve(strict=True)
        require(path.is_relative_to(BASE.parent) and path not in seen, 'path')
        seen.add(path)
        raw = path.read_bytes()
        if path == BASE/'RESULTS.csv':
            raw = b''.join(raw.splitlines(keepends=True)[:24])
        require(sha256(raw).hexdigest() == pin, name)
    required = {'RESULTS.csv', 'paylock173.py', 'payfields173.py',
                'ALLOWPAY173.md', 'PAYOUT173.md'}
    require(len(seen) == 1132 and {BASE/k for k in required} <= seen, 'frozen sources')
    require(BASE.parent/'payout100.py' in seen, 'calendar')


def collect(rows):
    output = {}
    for row in rows:
        rule = row['rule']
        key = rule, row['scenario']
        require(row['event'] == 'DELTA' and key in EXPECTED and key not in output, 'key')
        changes, indicators = row['changes'], row['indicators']
        require({'held', 'orders', 'fills'} <= changes.keys(), 'executions')
        sizes = rule.startswith(('134', '135', '136', '137', 'X1', '147'))
        require(('weight' in changes) == sizes, 'size')
        require(all(type(x) is int and x >= 0 for x in
                    [*changes.values(), *indicators.values()]), 'invalid count')
        # 108 X1 uses K0. Only its assignments, not the K1 replay, are evidence.
        if rule in SPECIAL_K0:
            require('rights' in indicators, 'missing K0 assignment')
            output[key] = dict(signals=bool(indicators['rights']))
            continue
        changed = {k for k, v in changes.items() if v}
        output[key] = dict(
            signals=any(indicators.values()) or bool(changed-{'held','orders','fills','weight'}),
            orders=bool(changes['orders']),
            positions=bool(changes['held'] or changes['fills']),
            sizes=bool(changes.get('weight')),
        )
    require(output.keys() == EXPECTED, 'coverage')
    return output


def group(out, names, times):
    groups = {k: set() for k in ('signals','orders','positions','sizes','execution_or_size')}
    for (rule, t), effects in out.items():
        if rule in names and t in times:
            for name, present in effects.items():
                if present:
                    groups[name].add(rule)
            if effects.get('positions') or effects.get('sizes'):
                groups['execution_or_size'].add(rule)
    return {name: sorted(values) for name, values in groups.items()}


def original_hits(names):
    raw = (HERE/'development_13.jsonl').read_bytes()
    require(sha256(raw).hexdigest() == SNAPSHOT, 'old goals')
    found = {}
    for rec in map(json.loads, raw.splitlines()):
        if rec['event'] != 'VERIFIED' or rec['strategy'] != 'S3':
            continue
        for row in rec['rows']:
            if row['id'] not in names:
                continue
            require(row['id'] not in found and len(row['hits']) == 4, 'four thresholds')
            found[row['id']] = sum(row['hits'])
    require(found.keys() == set(names), 'old decisions')
    return found


def verify(raw, pin):
    require(sha256(raw).hexdigest() == pin, 'journal')
    lines = raw.splitlines(keepends=True)
    start, panel, *rows, end = map(json.loads, lines)
    require(start['event'] == 'START' and start['purpose'] == 'PAY173', 'start')
    require(end['event'] == 'COMPLETE' and end['count'] == len(rows) and
            end['prefix'] == sha256(b''.join(lines[:-1])).hexdigest(), 'terminal')
    require(panel['event'] == 'PANEL' and panel['last'] == '2021-12-30' and
            (panel['raw'], panel['known'], panel['control_error']) == (171, 145, 0), 'panel')
    pins(start['files'])
    out = collect(rows)
    affected = group(out, MAIN, TIMES)
    return dict(pins=len(start['files']), cases=len(rows),
                primary={t: group(out, MAIN, [t]) for t in TIMES},
                any_scenario=affected, original_hits=original_hits(affected['execution_or_size']),
                other=group(out, OTHER, TIMES), controls=group(out, CHECKS, TIMES),
                rights_only=sorted(SPECIAL_K0))


if __name__ == '__main__':
    print(json.dumps(verify((BASE/'logPAY173.jsonl').read_bytes(), LOG), sort_keys=True))
