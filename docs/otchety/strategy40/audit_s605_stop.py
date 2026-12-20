"""Independently verify the retained bytes of the synthetic S6-05 budget stop."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import pyarrow.parquet as pq

from audit_c131 import HERE, BASE, demand, lines, read
from audit_s605_plan import CAP, FORECAST, META, SOURCE, verify as plan


STOP = '2e7823f80e2a9ef4c44dcf37a0376f7ef2a9d57bcd0198e67672e891fde94441'
INVENTORY = '80ece9cf142ca74083144565fd44575ad50a5cada333af745b542f2008dd259b'
SLOT = 262144


def verify():
    events = lines(read(SOURCE/'crash01.jsonl', STOP))
    demand([r['event'] for r in events] == ['START','FIT','ROOT','LOAD_START','STOP','ERROR'],
           'order of stop')
    begin,fit,location,stage,stop,error = events
    demand(begin['forecast'] == FORECAST and begin['calls'] == 0 and
           begin['limit'] == begin['reserve'] == CAP and begin['additional'] == 3*CAP, 'quota')
    read(SOURCE/'quota_s605.py', begin['runner'])
    read(HERE/'S6_BUDGET05.md', begin['decision'])
    first,report = lines(read(SOURCE/'prefix01.jsonl', INVENTORY))
    read(SOURCE/'prefix_s605.py', first['code'])
    demand(first['event'] == 'START' and first['attempt'] == STOP and first['plan'] == FORECAST
           and report['event'] == 'VERIFIED' and first['calls'] == report['calls'] == 0, 'inventory')
    demand(stage['role'] == stop['role'] == 'author' and
           'C131 disk budget exhausted' in error['message'], 'cause')
    predictions = plan()[1:3]
    demand(fit['charges'] == [p['reserved'] for p in predictions] and fit['under'] == CAP, 'fit')
    root = Path(location['path'])
    folder = root/'author'
    demand(root.resolve() == root and root.parent == BASE and root.name.startswith('s605-load01-')
           and list(root.iterdir()) == [folder], 'only first side')
    entries = predictions[0]['entries']
    count = report['parquet']
    demand(0 < count < len(entries) and entries[count-1]['key'] == report['last'], 'boundary')
    expected = {'boot.jsonl','probe.bin','clone.bin','service.bin','load.csv','emergency.bin',
                'selected/START.json','selected/lifecycle.jsonl'}
    expected.update(f'selected/{i:03}.parquet' for i in range(count))
    demand({p.relative_to(folder).as_posix() for p in folder.rglob('*')} == expected | {'selected'},
           'inventory contents')
    boot, = lines(read(folder/'boot.jsonl'))
    start, = lines(read(folder/'selected/START.json'))
    demand([start] == lines(read(folder/'selected/lifecycle.jsonl')) and
           boot['scope'] == 'S605_LOAD' and start['name'] == 'LOAD' and
           all(e['run_id'] == boot['run_id'] and e['status'] == 'START' and e['role'] == 'author'
               and e['provenance_sha256'] == FORECAST for e in (start,boot)), 'scope')
    items = [('selected',None,None)]
    tallies = Counter()
    seen = set()
    for path in sorted(expected):
        file = folder/path
        stat = file.stat()
        seen.add((stat.st_dev, stat.st_ino))
        raw = read(file)
        length = len(raw)
        tallies['logical'] += length
        if path == 'emergency.bin':
            demand(raw == b'\xa5'*SLOT and stat.st_blocks*512 >= SLOT, 'clean emergency reserve')
            continue
        digest = sha256(raw).hexdigest()
        items.append((path,length,digest))
        if path.endswith('.parquet'):
            entry = entries[int(file.stem)]
            demand(entry['logical'] == length and entry['sha'] == digest and
                   pq.read_metadata(file).num_rows == entry['rows'], 'payload '+path)
            kind = ('original' if entry['clone'] is None else
                    'copy' if entry['charge'] == META else 'patch')
            tallies[kind] += 1
            tallies[kind+'_bytes'] += length
            tallies[kind+'_est'] += entry['charge']
    demand(len(seen) == len(expected) == report['files'] and
           sha256(json.dumps(sorted(items),separators=(',',':')).encode()).hexdigest() == stop['prefix'],
           'file identity or prefix')
    demand(tallies['logical'] == stop['logical'] and all(report[k] == v for k,v in tallies.items()),
           'storage totals')
    outstanding = sum(entry['charge'] for entry in entries[count:])
    demand(report['outstanding'] == outstanding and report['budget'] == CAP and
           stop['observed'] == stop['charged'] == CAP+report['over'] > CAP and
           stop['estimate']+report['extra'] == stop['observed'] and
           stop['estimate']+outstanding+2**20+SLOT+2*META <= CAP, 'stop reconciliation')
    return dict(parquet=count, files=len(seen), remaining_tables=len(entries)-count,
                over=report['over'], extra=report['extra'], outstanding=outstanding)


if __name__ == '__main__':
    print(verify())
