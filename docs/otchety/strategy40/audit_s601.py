"""Cross-check the three published S6-01 synthetic pairs. No historical entry point."""
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from pathlib import Path

import pyarrow.parquet as pq

from audit_c131 import HERE, BASE, demand, read, lines, unique

ARMS = 'CTRL REF N RA A UB B HC C'.split()
PINS = {
    'edge_01': ('5ccf527de757931998a31e8aebd1dbf218d750e9978bc308712bbbdf51bce10c', 5210871,
                [110,96,33,17,80,80,31,16]),
    'oracle_05': ('149f13f8e8dc59eaede447c80ba051f4abe30ab1d9a9883ef21a1320315972b3', 1403635,
                  [1,1,0,0,1,1,1,1]),
    'cash_01': ('5aa76042f13a5c3f6dfed76657d883210f234ca9296cdc6b6df2c7f2b61378df', 1403518,
                [0]*8),
}


def digest(raw):
    return sha256(raw).hexdigest()


def verify_role(root, published, calls, head, result, ids):
    role = root.name
    kind = head['kind']
    inv = published['inventory']
    paths = list(root.rglob('*'))
    demand(all(not p.is_symlink() for p in paths),'link')
    demand({str(p.relative_to(root)) for p in paths if p.is_file()}==set(inv),'inventory')
    demand(len(inv)==published['entries']==273 and published['role']==role,'publication')
    demand(0<published['charged']<=256*1024**2,'test quota')
    counts, records = {}, {}
    for key,pin in inv.items():
        raw = read(root/key,pin)
        if key.endswith('.parquet'):
            counts[key] = pq.read_metadata(BytesIO(raw)).num_rows
        elif key.endswith('.json'):
            records[key] = json.loads(raw,object_pairs_hook=unique)
    source = records['selected/inputs.json']
    bound = published['bound']
    demand(source['role']==role and inv['selected/inputs.json']==bound,'inputs')
    for item in source['files'].values():
        key = 'selected/'+item['path']
        demand(item['sha256']==inv[key] and item['rows']==counts.pop(key),'source')
    demand(sum(counts.values())==result['rows'] and len(counts)==234,'rows')
    provenance = records['selected/provenance.json']
    meta = provenance['provenance']
    demand(meta['synthetic'] is True and meta['kind']==kind and meta['role']==role
           and meta['code']==head['code'],'scope')
    boot = lines(read(root/'boot.jsonl'))
    journal = read(root/'selected/lifecycle.jsonl')
    life = lines(journal)
    demand([r['status'] for r in boot]==['START','SUCCESS'],'boot')
    demand([r['status'] for r in life]==['RUN_START']+['START','SUCCESS']*9+['RUN_SUCCESS'],'lifecycle')
    demand(all(r['role']==role and r['run_id']==source['run_id']==provenance['run_id']
               and r['provenance_sha256']==provenance['provenance_sha256'] for r in boot+life),'identity')
    done = records['selected/completion.json']
    prefix = b''.join(journal.splitlines(keepends=True)[:-1])
    demand(len(prefix)==done['lifecycle_prefix_size'] and digest(prefix)==done['lifecycle_prefix_sha256'],
           'completion prefix')
    demand(len(done['attempts'])==9 and len(done['inventory'])==261 and
           all(inv['selected/'+k]==v for k,v in done['inventory'].items()),'completion')
    raw = read(root/'attempts.csv').splitlines(keepends=True)
    rows = list(csv.reader(line.decode() for line in raw))
    demand(len(rows)==10,'number of calls')
    views = 0
    for i,arm in enumerate(ARMS,1):
        call = calls[i-1]
        a,b = life[2*i-1:2*i+1]
        token = a['attempt_id']
        demand(re.fullmatch('[a-f0-9]{32}',token) and token not in ids,'id')
        ids.add(token)
        name = 'S6-01:'+arm
        demand(a==call['start'] and call['role']==role and a['name']==name and a['inputs']==bound,'start')
        demand(call['registry']==digest(b''.join(raw[:i+1])),'CSV prefix')
        label = f"{name}; START; synthetic S6-01 {kind}; attempt_id={token}; run_id={a['run_id']}; " \
                f"provenance_sha256={a['provenance_sha256']}; inputs={bound}"
        demand(rows[i]==[str(i),label]+['']*6,'CSV')
        demand(done['attempts'][token]==dict(name=name,terminal='SUCCESS',strategy='S6'),'end')
        folder = 'selected/id_'+name.encode().hex()+'_'+token+'/'
        demand(records[folder+'START.json']==a and 'selected/'+b['manifest']==folder+'manifest.json'
               and b['manifest_sha256']==inv[folder+'manifest.json'],'binding')
        m = records[folder+'manifest.json']
        demand(all(a[k]==b[k]==m[k] for k in ('name','strategy','inputs','attempt_id',
                                               'provenance_sha256','run_id')),'manifest')
        for view,item in m['views'].items():
            views += 1
            for key,info in item['artifacts'].items():
                path = 'selected/'+info['path']
                demand(path==folder+view+'/'+key+'.parquet' and inv[path]==info['sha256']
                       and counts.pop(path)==info['rows'],'table')
                if key=='trades' and arm!='CTRL':
                    demand(info['rows']==result['trades'][arm],'trade count')
                    if kind=='oracle' and info['rows']:
                        t, = pq.ParquetFile(root/path).read().to_pylist()
                        demand(str(t['vhod'])=='2018-02-16 18:20:00' and str(t['vyhod'])=='2018-02-19 10:10:00'
                               and t['cena_vhoda']==100 and t['cena_vyhoda']==102
                               and abs(t['rezultat']-(math.log(1.02)-.001))<1e-12,'oracle')
    stamp = records['review/SUCCESS.json']
    demand(views==12 and stamp['role']==role and stamp['inputs']==bound and stamp['kind']==kind
           and published['review']==inv['review/SUCCESS.json'],'review')
    demand(stamp['family']==inv['review/family.json'] and
           len(records['review/family.json']['rows'])==36,'family')
    for key,v in stamp['files'].items():
        name = 'review/'+key+'.parquet'
        demand(counts.pop(name)==v['rows'] and v['sha']==inv[name],'review table')
    demand(not counts,'unaccounted')


def audit():
    ids = set()
    for fixture,(pin,rows,trades) in PINS.items():
        root = BASE/('S601_'+fixture)
        wave = lines(read(root/'wave.jsonl',pin))
        head = wave[0]
        demand([r['event'] for r in wave]==['START']+(['CALL']*9+['PUBLISHED'])*2+['PASS'],'events')
        demand(head['history']==0 and head['kind']==fixture.split('_')[0],'synthetic')
        for file,h in head['code'].items():
            demand(Path(file).name==file,'pin')
            read((HERE if file=='S6_CONDITIONAL_REVIEW.md' else HERE/'S6')/file,h)
        result = wave[-1]['result']
        demand(result['views']==12 and result['rows']==rows and result['tables']==234
               and result['positions']==204 and 0<=result['max_abs']<1e-12
               and result['trades']==dict(zip(ARMS[1:],trades)),'result')
        for i,role in [(10,'author'),(20,'independent')]:
            verify_role(root/role,wave[i],wave[i-9:i],head,result,ids)
        print(fixture,'PASS',rows,pin)
    demand(len(ids)==54,'identity coverage')


if __name__=='__main__':
    audit()
