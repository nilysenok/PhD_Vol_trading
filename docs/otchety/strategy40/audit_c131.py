"""Coordinator's metadata check. No access to prices, historical tables or strategy runners."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2] / 'data/run/strategy40/S6'
CHECK = HERE / 'S6/preflight'
NAMES = ['C131:' + k + '-S6' for k in 'CTRL REF118 BASE LEFT RIGHT OLD DAY T'.split()]


def demand(ok, why):
    if not ok:
        raise ValueError(why)


def read(path, pin=None):
    demand(path == path.resolve(strict=True) and path.is_file() and path.stat().st_nlink == 1, path)
    raw = path.read_bytes()
    if pin:
        demand(sha256(raw).hexdigest() == pin, path)
    return raw


def unique(pairs):
    demand(len(pairs) == len(dict(pairs)), 'duplicate field')
    return dict(pairs)


def lines(data):
    return [json.loads(row, object_pairs_hook=unique) for row in data.splitlines()]


def verify_tree(root, events, scope, role, identities):
    pub, = [e for e in events if e['event'] == 'PUBLISHED']
    files = pub['files']
    actual = set()
    for path in root.rglob('*'):
        demand(not path.is_symlink(), 'linked evidence')
        if path.is_file():
            name = path.relative_to(root).as_posix()
            read(path, files[name])
            actual.add(name)
    demand(actual == set(files) and sum(k.endswith('.parquet') for k in files) == 232, 'inventory')
    demand(pub['charged'] < 2**30 and pub['role'] == role, 'scope')
    boot = lines(read(root / 'boot.jsonl'))
    journal = lines(read(root / 'selected/lifecycle.jsonl'))
    demand([r['status'] for r in boot] == ['START', 'SUCCESS'], 'boot')
    demand([r['status'] for r in journal] == ['RUN_START'] + ['START', 'SUCCESS']*8 + ['RUN_SUCCESS'],
           'sequence')
    demand(all(r['role'] == role and r['run_id'] == boot[0]['run_id'] and
               r['provenance_sha256'] == boot[0]['provenance_sha256'] for r in boot+journal), 'scope')
    starts = journal[1:-1:2]
    demand(starts == [r['start'] for r in events if r['event'] == 'CALL'] and
           [r['name'] for r in starts] == NAMES, 'calls')
    records = list(csv.reader(read(root / 'attempts.csv').decode().splitlines()))
    demand(len(records) == 9, 'accounting')
    prefixes = read(root / 'attempts.csv').splitlines(keepends=True)
    calls = [e for e in events if e['event'] == 'CALL']
    for i, (start, end, row) in enumerate(zip(starts, journal[2:-1:2], records[1:]), 1):
        aid = start['attempt_id']
        demand(aid == end['attempt_id'] and aid not in identities and re.fullmatch('[a-f0-9]{32}', aid),
               'attempt')
        identities.add(aid)
        fields = ['attempt_id', 'run_id', 'provenance_sha256']
        label = '; '.join([start['name'], 'START', scope+' T-S6']+[k+'='+start[k] for k in fields])
        demand(row == [str(i), label]+['']*6, 'unregistered start')
        demand(sha256(b''.join(prefixes[:i+1])).hexdigest() == calls[i-1]['registry'], 'CSV prefix')
        prefix = 'selected/id_'+start['name'].encode().hex()+'_'+aid+'/'
        demand(json.loads(read(root / prefix / 'START.json')) == start and
               end['name'] == start['name'] and files[prefix+'manifest.json'] == end['manifest_sha256'],
               'manifest binding')
    print(scope, role, len(files), 'files, 232 tables, 8 calls, charged', pub['charged'])


def receipt(role, attempt, proof_pin, log_pin):
    """Verify only file hashes, STARTs and bookkeeping for a completed historical role."""
    demand(role in ('author','independent') and re.fullmatch('[0-9]{2}', attempt), 'role')
    demand(all(re.fullmatch('[a-f0-9]{64}', pin) for pin in (proof_pin,log_pin)), 'pins')
    name = 'C131_'+role+'_'+attempt
    go = read(HERE/(name+'.json'))
    auth, = lines(go)
    demand(auth == dict(decision='GO', round='C131', role=role, attempt=attempt, proof_sha256=proof_pin,
                        out='data/run/strategy40/S6/'+name, calls=8, cutoff='2021-12-30'), 'decision')
    proof = lines(read(CHECK/('check'+attempt+'.jsonl'), proof_pin))
    demand(proof[-1]['event'] == 'PASS', 'incomplete check')
    root = BASE/name
    history = lines(read(root/'run.jsonl', log_pin))
    demand([row['event'] for row in history] == ['START','BOOT']+['CALL']*8+['PUBLISHED','SUCCESS']
           and all(row['role'] == role for row in history), 'role incomplete')
    start, boot = history[:2]
    demand(start['go'] == sha256(go).hexdigest() and start['proof'] == proof_pin
           and start['sources'] == proof[-1]['context_sha'] and start['attempt'] == attempt, 'binding')
    payload = read(root/role/'boot.jsonl').splitlines(keepends=True)[0]
    demand(sha256(payload).hexdigest() == boot['boot'] and json.loads(payload)['run_id'] == boot['run'],
           'BOOT mismatch')
    pub = history[-2]
    # Budget.check measures additional volume-wide use again after PUBLISHED.
    demand(0 <= pub['counted'] <= pub['charged'] <= history[-1]['charged'] <= 2**30 and
           len(pub['files']) == 267 and
           sum((root/role/k).stat().st_size for k in pub['files']) == pub['logical'] and
           all(pub['files'][k] == v for k,v in pub['binding'].items()), 'publication')
    verify_tree(root/role, history, 'R', role, set())
    read(root/'run.jsonl', log_pin)
    print('PASS', name, log_pin)


def verify_originals(root, records, role):
    base = root/'generated'/role
    setup, = [e for e in records if e['event'] == 'SETUP_DONE']
    first, second = setup['pins']
    provenance = json.loads(read(base/'provenance.json', first))['provenance']
    demand(provenance['synthetic'] is True and provenance['role'] == role, 'synthetic scope')
    runs = lines(read(base/'lifecycle.jsonl', second))
    success, = [e for e in runs if e['name'] == 'C118:S6-1' and e['status'] == 'SUCCESS']
    folder = 'id_433131383a53362d31_' + success['attempt_id']
    demand(re.fullmatch('id_433131383a53362d31_[a-f0-9]{32}', folder)
           and success['manifest'] == folder+'/manifest.json', 'fixture location')
    manifest = json.loads(read(base/folder/'manifest.json', success['manifest_sha256']))
    ref = records[-1]
    demand(ref['synthetic_originals'] is True and ref['manifest'] == success['manifest_sha256'],
           'reference source')
    names = ('positions dni trades rate best5_selected best5_ranking best5_reduced_days orders '
             'ledger decisions events evening crossings c105_rate_base_nominal c105_rate_adjusted_nominal '
             'c105_rate_base_calendar c105_rate_adjusted_calendar').split()
    demand(set(ref['witness']) == set(names), '17 witnesses')
    for key in names:
        item = manifest['views']['primary']['artifacts'][key]
        demand(item['path'] == folder+'/primary/'+key+'.parquet' and
               item['sha256'] == ref['witness'][key], 'synthetic table '+key)
        read(base/item['path'], item['sha256'])


def check_synthetic(proof):
    data = read(proof)
    events = lines(data)
    demand([r['event'] for r in events] == ['START', 'TESTS', 'TESTS', 'TESTS', 'PAIR', 'PAIR', 'PASS'],
           'proof')
    demand(events[0]['scope'] == 'generated', 'scope')
    for name, pin in events[0]['context']['extra'].items():
        read(Path(name), pin)
    restored = proof.name != 'check01.jsonl'
    for task, count in zip(events[1:3], (388,26 if restored else 17)):
        found = re.search(r'\b(\d+) passed', task['log'])
        demand(task['exit'] == 0 and found and int(found[1]) >= count, 'synthetic tests')
    load = lines(events[3]['log'].encode())
    demand(events[3]['exit'] == 0 and [r['role'] for r in load] == ['author', 'independent'] and
           all(r['rows'] == 110292681 and r['files'] == 232 and r['remaining'] > 0 for r in load), 'load')
    identities = set()
    for entry, scope in zip(events[4:6], ('cash', 'positive')):
        name = proof.stem+'-'+scope+'.jsonl'
        demand(entry['name'] == name, 'pair')
        pair = lines(read(CHECK/name, entry['digest']))
        demand(pair[0] == dict(event='START', kind=scope, scope='generated') and
               pair[-1]['event'] == 'PASS' and pair[1]['context'] == events[0]['context'], 'pair binding')
        root = Path(pair[2]['root'])
        demand(root.parent == BASE and re.fullmatch('bridge-[a-z0-9_]+', root.name), 'fixture path')
        for role in ('author','independent'):
            records = [r for r in pair if r.get('role') == role]
            ref = records[-1]
            demand(ref['event'] == 'REFERENCE' and ref['tables'] == 13 and ref['max_abs'] == 0 and
                   ref['orders'] == ref['filled'] == (238 if scope == 'positive' else 0), 'reference')
            verify_tree(root/role, records, scope, role, identities)
            if restored:
                verify_originals(root, records, role)
        result = pair[-2]
        demand(result['event'] == 'MATCH' and result['books']['position_arrays'] == 187 and
               result['analysis']['gates'] == 87, 'matrix')
        for key, n in [('books',217), ('analysis',15)]:
            obj = result[key]
            demand(obj['status'] == 'PASS' and obj['max_abs'] <= 2e-12 and obj['tables'] == n, key)
    print('PASS', sha256(data).hexdigest())


if __name__ == '__main__':
    demand(len(sys.argv) == 2 and re.fullmatch(r'check[0-9]{2}\.jsonl', sys.argv[1]), 'CHECK filename')
    check_synthetic(CHECK/sys.argv[1])
