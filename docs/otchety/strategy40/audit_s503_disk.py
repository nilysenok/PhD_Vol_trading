"""Audit artificial S5-03 stress placement against the previously measured sizes."""
from io import BytesIO
import json
import re
import sys

import pyarrow.parquet as pq

from audit_c131 import demand, lines, read
from audit_s503 import BASE, FORECAST, GIB, PINS, ROLES, SOURCE, digest, estimate, trials


def coverage():
    pin = 'a0e2f8c818111f324c4b7469c9bdb078c4a4ffd9c296615a7ee61ac09b9a097d'
    log = lines(read(SOURCE/'replay01.jsonl',pin))
    demand([r['event'] for r in log]==['START','PAIR','PAIR','PAIR','SUCCESS'] and
           all(r['calls']==0 for r in log) and log[0]['pins']==PINS and
           log[-1]['original_calls']==144,'replay')
    contrasts = [(k,'base') for k in ('A','B','C','AP','BP','CP','CQ','A_B','A_C','B_C')]
    contrasts += [(k,'visits') for k in 'ABC']+[('CP','direct'),('CP','reverse')]
    expected = {f'{prefix}{name}_{part}_{kind}' for name,kind in contrasts
                for part in ('R1','R2') for prefix in ('','E_')}
    for mode,event in zip(PINS,log[1:-1]):
        p = event['proof']
        demand(p['name']==mode and p['pin']==PINS[mode] and
               (p['calls'],p['files'],p['tables'])==(48,646,534),'trial')
        demand(set(p['groups'])==expected,'group names')
        if mode=='matrix':
            for weight,x,y in p['groups'].values():
                demand(0<weight<=min(x['n'],y['n']),'weight')
                for g in (x,y):
                    demand(g['n']>=136 and g['dates']>=72 and g['tickers']==17,'coverage')
    print('matched comparisons',len(expected))


def placement(plan,pin):
    demand(re.fullmatch('[a-f0-9]{64}',pin),'placement SHA')
    log = lines(read(SOURCE/'place01.jsonl',pin))
    demand([r['event'] for r in log]==['START']+['ROLE_START','ROLE_END']*2+['SUCCESS']
           and all(x['calls']==0 for x in log) and log[0]['name']=='placement503_01'
           and log[0]['pin']==FORECAST,'placement')
    demand(log[0]['code']==digest(b'|'.join(read(SOURCE/k) for k in ('forecast.py','place.py'))),'code')
    for i,role in enumerate(ROLES):
        folder = BASE/'placement503_01'/role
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
        demand(len(files)==end['count']==267 and 0<end['measured']<=end['charged']<GIB and
               digest(json.dumps(files,sort_keys=True).encode())==end['files'],'storage')
        print(role,'placed',end['charged'])


if __name__=='__main__':
    demand(len(sys.argv)==2,'placement SHA required')
    trials()
    coverage()
    placement(estimate(),sys.argv[1])
