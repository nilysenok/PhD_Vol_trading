"""Read-only cross-check of the two retained, interrupted synthetic C131 trees."""
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
FIXTURE = PROJECT / 'data/run/strategy40/S6/limit-m21rucwf'
LOGS = HERE.parent / 'S6/preflight'
PIN = 'ef38be7b79debfdd6aff885e5c73a943cfbe01b88c9ccca7ebb2455d485e0c44'
MIB = 2**20
GIB = 1024*MIB


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(2*MIB), b''):
            h.update(buf)
    return h.hexdigest()


def count(key):
    # Independent calendar enumeration and row bounds for the exact CTRL-355 specification.
    policy, view, table = key.split('/')
    dates = [date(2014, 1, 1) + timedelta(days=n) for n in range(2921)]
    check(dates[-1] == date(2021, 12, 30), 'end')
    R = [day for day in dates if day.year >= 2015]
    wd = lambda seq: 17*sum(day.weekday() < 5 for day in seq)
    w, r = wd(dates), wd(R)
    if policy == 'analysis':
        return dict(amount=7*3**3, cell=18*7*5, daily=7*17*len(R), delta=6*3, flow=(2*5+2)*r,
                    gate=5+4+48+12+2+10+6, hours=2*6*257, joint=4*len(dates), loss=2*6*10,
                    match=6*r, member=(4+1)*r, night=5*r, pair=4*r, risk=7*17, trade=7*r)[table]
    ctrl = policy == 'CTRL'
    rank = 22*r+17*2 if ctrl else r
    tr = 22*w if view == 'original_unmasked_standard' else rank
    if table == 'rate' or table == 'source_calendar' or table.startswith('c105_'):
        return len(dates)
    if table == 'positions':
        return w*54 if view.endswith('_standard') else 17*144*len(dates)
    if table in ('dni', 'best5_reduced_days', 'source_common'):
        return len(dates)*17
    if table in ('flags', 'decisions', 'events'):
        return 0 if ctrl else w*(1 if policy in ('DAY', 'REF118') else 2)
    return dict(trades=tr, ledger=2*tr, best5_ranking=rank, best5_selected=(rank+19)//20,
                orders=r, edges=r, crossings=0 if policy == 'DAY' else w*72,
                evening=0 if policy == 'DAY' else w, day_hours=0 if policy == 'REF118' else w*6,
                source_native=w*54)[table]


def verify_tree(root, crash, recovered, plan, pin):
    role = root.name
    seal = crash['seal']
    check(root.resolve(strict=True) == root and root.stat().st_ino == seal['root'], 'root')
    check(crash['role'] == recovered['role'] == plan['role'] == role
          and crash['code'] == 73 and recovered['duplicate_rejected'] is True, 'role')
    check(json.loads((root.parent / (role+'.json')).read_bytes()) == seal, 'receipt')
    files = sorted(root.rglob('*'))
    prefix, inodes = [], set()
    for path in files:
        check(not path.is_symlink() and (path.is_dir() or path.is_file()), 'file type')
        if path.name == 'emergency.bin':
            continue
        st = path.stat()
        check(st.st_ino not in inodes and (path.is_dir() or st.st_nlink == 1), 'inode')
        inodes.add(st.st_ino)
        prefix.append((str(path.relative_to(root)), None if path.is_dir() else st.st_size,
                       None if path.is_dir() else sha(path)))
    tree = sha256(json.dumps(sorted(prefix), separators=(',', ':')).encode()).hexdigest()
    check(tree == seal['prefix'] == recovered['prefix'], 'prefix')
    entries = plan['entries']
    check(len(entries) == len(set(r['key'] for r in entries)) == len(list(root.rglob('*.parquet')))
          == 232, 'inventory')
    items = {name: (size, h) for name, size, h in prefix}
    for i, e in enumerate(entries):
        name = f'selected/{i:03}.parquet'
        check(items[name] == (e['logical'], e['sha']), name)
        meta = pq.ParquetFile(root / name).metadata
        check(meta.num_rows == e['rows'] == count(e['key']), 'row limit '+e['key'])
        if e['key'].endswith('/positions'):
            check(meta.num_row_groups == 1, 'position groups')
        j = e['clone']
        check(j is None or (0 <= j < i and
              (e['key'].endswith('/positions') or entries[j]['sha'] == e['sha'])), 'clone')
    check(sum(e['rows'] for e in entries) == plan['rows'] and
          sum(e['logical'] for e in entries) == plan['logical'], 'totals')
    for column, key in [('charge', 'reserved'), ('full', 'without_clone')]:
        check(sum(e[column] for e in entries)+16*MIB+262144+2*16384 == plan[key], 'estimate')
    raw = (root / 'emergency.bin').read_bytes()
    n = int.from_bytes(raw[:8], 'big')
    check(len(raw) == 262144 and n <= 262144-72 and not any(raw[n+8:-64])
          and sha256(raw[:-64]).hexdigest().encode() == raw[-64:]
          and sha256(raw).hexdigest() == recovered['proof'], 'emergency')
    start = (root / 'selected/lifecycle.jsonl').read_bytes()
    check(start == (root / 'selected/START.json').read_bytes()
          and json.loads(start) == seal['start'] and seal['start']['role'] == role
          and seal['start']['provenance_sha256'] == pin, 'start')
    event = dict(role=role, run_id=seal['start']['run_id'], attempt_id=seal['start']['attempt_id'],
                 status='INTERRUPTED', prefix_sha256=sha256(start).hexdigest(), provenance_sha256=pin)
    check(json.loads(raw[8:8+n]) == dict(tree=tree, event=event)
          and event == recovered['terminal'], 'terminal')
    check(plan['reserved'] <= GIB and GIB - recovered['remaining'] == recovered['charged']
          == max(recovered['estimated'], recovered['observed']) <= GIB, 'budget')
    return dict(role=role, rows=plan['rows'], files=len(entries), prefix=tree,
                planned=plan['reserved'], charged=recovered['charged'], remaining=recovered['remaining'])


def main():
    crash, forecast = LOGS/'crash01.jsonl', LOGS/'limit02.jsonl'
    check(sha(crash) == PIN, 'crash pin')
    records = list(map(json.loads, crash.read_bytes().splitlines()))
    plan = list(map(json.loads, forecast.read_bytes().splitlines()))
    check([x['event'] for x in records] == ['START', 'ROOT'] + ['LOAD_START', 'CRASH', 'RECOVERED']*2
          + ['PASS'] and [x['event'] for x in plan] == ['START', 'FORECAST', 'FORECAST', 'FIT'], 'status')
    check(records[0]['forecast'] == sha(forecast) and records[0]['runner'] == sha(LOGS/'rupture.py')
          and records[1]['path'] == records[-1]['retained'] == str(FIXTURE), 'pins')
    for name in ('forecast.py','envelope.py','LIMITS2.md'):
        check(sha(LOGS / name) == plan[0]['inputs'][name], name)
    for i, role in enumerate(('author', 'independent')):
        print(json.dumps(verify_tree(FIXTURE/role, records[3+3*i], records[4+3*i],
                                     plan[1+i], sha(forecast)), sort_keys=True))


if __name__ == '__main__':
    main()
