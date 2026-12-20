"""Verify artificial S5-02 trials and their storage limit. No market data or trading callbacks."""
from hashlib import sha256
from io import BytesIO
import json
import re
import sys

import pyarrow.parquet as pq

from audit_c131 import HERE, demand, lines, read

BASE = HERE.parents[2]/'data/run/strategy40/S5'
SOURCE = HERE/'S5/s502'
PINS = {
    'cash':'6cdca8d94057666dbea89db6c418c06e647ec9063e82bac5f2a55560fa4c6fef',
    'positive':'3abb117e90f913096420be13fd2ab99c10327a5bf3790f2e2b02dc26a71b3b0c',
    'matrix':'e229124ab16e4c961259a159e8775ef65367ada7f33a2f2e865868649d55e0d1',
}
FORECAST = '363619cdaab7a12413350ea7a73159b2c6dd62d0de076218c622d5df0ee3849d'
ROLES = ['author','independent']
ARMS = 'P AQ A BK BU B CK CW C'.split()
BOOKS = ['REF118','E_REF',*ARMS,*['E_'+x for x in ARMS]]
GIB = 2**30


def digest(raw):
    return sha256(raw).hexdigest()


def role_files(folder,scope,rows,seen):
    demand(all(x['role']==folder.name for x in rows),'role')
    inv = rows[-1]['files']
    paths = list(folder.rglob('*'))
    demand(not any(x.is_symlink() for x in paths) and len(inv)==273
           and set(inv)=={x.relative_to(folder).as_posix() for x in paths if x.is_file()},'inventory')
    demand(sum(x.endswith('.parquet') for x in inv)==225,'Parquet count')
    for path,pin in inv.items():
        read(folder/path,pin)
    reg = read(folder/'attempts.csv',inv['attempts.csv']).splitlines(keepends=True)
    hist = lines(read(folder/'selected/lifecycle.jsonl',inv['selected/lifecycle.jsonl']))
    demand([x['status'] for x in hist]==['RUN_START']+['START','SUCCESS']*20+['RUN_SUCCESS'],'lifecycle')
    demand([x['name'] for x in hist[1:-1:2]]==['S5-02:'+x for x in BOOKS],'order')
    demand(len(reg)==21 and 0<rows[-1]['charged']<=scope['cap'],'CSV or budget')
    for i,rec in enumerate(rows[3:-1]):
        demand(rec['start']==hist[2*i+1] and digest(b''.join(reg[:i+2]))==rec['csv'],'registry')
        uid = rec['start']['attempt_id']
        demand(uid not in seen and re.fullmatch('[a-f0-9]{32}',uid) and hist[2*i+2]['attempt_id']==uid,'ID')
        seen.add(uid)
    return rows[-1]['charged']


def trials():
    seen = set()
    for mode,pin in PINS.items():
        folder = BASE/f'candidate502_{mode}_01'
        log = lines(read(folder/'wave.jsonl',pin))
        demand([r['status'] for r in log]==['START']+
               (['SETUP','OPEN','BOOT']+['CALL']*20+['PUBLISHED'])*2+['SUCCESS'],'state')
        s = log[0]
        demand(s['mode']==mode and s['name']==folder.name and s['calls_R']==0
               and s['cap']==2**28 and s['reserve']>=2*GIB+2**28,'scope')
        sizes = [role_files(folder/role,s,log[1+24*j:25+24*j],seen) for j,role in enumerate(ROLES)]
        result = log[-1]['result']
        demand(result['maximum']==result['ref']['max_abs_table_delta']==0
               and all(len(result['roles'][r])==17 for r in ROLES),'comparison')
        books = result['books']
        demand(set(books)==set(BOOKS[1:]),'book names')
        if mode=='cash':
            demand(not any(b['trades'] for b in books.values()),'empty trial')
        if mode=='matrix':
            demand(books['P']['trades']==1319 and books['E_REF']['trades']==119 and
                   all(books[c]['trades']==400 and books['E_'+c]['trades']==519 for c in 'ABC'),'matrix')
        print(mode,sizes)
    demand(len(seen)==120,'calls')


def estimate():
    log = lines(read(SOURCE/'estimate01.jsonl',FORECAST))
    demand([x['event'] for x in log]==['START','SCHEMA','MEASURED','SCHEMA','MEASURED','FITS']
           and all(x['calls']==0 for x in log) and log[0]['source']==PINS['matrix'],'estimate')
    for name,pin in log[0]['code'].items():
        read(HERE/'S5'/name,pin)
    for i,role in enumerate(ROLES):
        desc,m = log[1+2*i:3+2*i]
        demand(role==desc['role']==m['role'],'role')
        items = m['items']
        demand([(a,b,n) for a,b,n,_ in desc['specs']]==[(x['name'],x['kind'],x['rows']) for x in items],
               'projection')
        demand(len(items)==len({(x['name'],x['kind']) for x in items})==225 and
               sum(x['rows'] for x in items)==desc['rows']==155942518,'size')
        demand(all(x['charge']>=x['size'] and x['charge']%desc['block']==0 and
                   re.fullmatch('[a-f0-9]{64}',x['sha']) for x in items),'charges')
        total = sum(x['charge'] for x in items)+log[0]['service']+log[0]['safety']
        demand(total==m['charge']==log[-1]['charges'][i]<=GIB,'limit')
        print(role,desc['rows'],len(items),total,GIB-total)
    return log


def placement(plan,pin):
    demand(re.fullmatch('[a-f0-9]{64}',pin),'placement SHA')
    log = lines(read(SOURCE/'place01.jsonl',pin))
    demand([r['event'] for r in log]==['START']+['ROLE_START','ROLE_END']*2+['SUCCESS']
           and all(x['calls']==0 for x in log) and log[0]['name']=='placement502_01'
           and log[0]['pin']==FORECAST,'placement')
    demand(log[0]['code']==digest(b'|'.join(read(SOURCE/k) for k in ('forecast.py','place.py'))),'code')
    for i,role in enumerate(ROLES):
        folder = BASE/'placement502_01'/role
        begin,end = log[1+2*i:3+2*i]
        demand(begin['role']==end['role']==role and begin['initial']>(5-i)*GIB,'reservation')
        files = {}
        for item in plan[2*i+2]['items']:
            key = item['name']+'__'+item['kind']+'.parquet'
            demand('/' not in key and key not in files,'file key')
            raw = read(folder/key,item['sha'])
            demand(len(raw)==item['size'] and pq.read_metadata(BytesIO(raw)).num_rows==item['rows'],'table')
            files[key] = item['sha']
        demand({p.name for p in folder.iterdir()}==set(files)|{'emergency.bin'},'inventory')
        demand(len(files)==end['count']==225 and 0<end['measured']<=end['charged']<GIB and
               digest(json.dumps(files,sort_keys=True).encode())==end['files'],'storage')
        print(role,'placed',end['charged'])


if __name__=='__main__':
    demand(len(sys.argv)<=2,'optional placement SHA')
    trials()
    plan = estimate()
    if len(sys.argv)==2:
        placement(plan,sys.argv[1])
