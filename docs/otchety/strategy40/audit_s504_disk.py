"""Cross-check the synthetic S5-04 arithmetic, support, file sizes and all placement SHA."""
from fractions import Fraction
from io import BytesIO
import json
import re
import sys

import pyarrow.parquet as pq

from audit_c131 import demand, lines, read
from audit_s504 import BASE, FORECAST, GIB, PINS, ROLES, SOURCE, consistency, digest, estimate, trials

REPLAY='f06865929ae134a17c14f0cb9396b2bcb2172870dd4dbc031f0b9b4f333b5c55'
PLACEMENT='f6b1fdb881d4a7655d2c22dd78822d67a5bb75b6f2dc79f1f104794e30b8e0bf'


def ratio(pair):
    return Fraction(*map(int,pair))


def coverage(expected):
    log=lines(read(SOURCE/'replay02.jsonl',REPLAY))
    demand([r['event'] for r in log]==['START','PAIR','PAIR','PAIR','SUCCESS'] and
           not any(r['calls'] for r in log) and log[0]['pins']==PINS and
           log[-1]['original_calls']==156,'replay')
    for file,pin in log[0]['methods'].items():
        read(SOURCE/file,pin)
    data=lines(read(SOURCE/'diagnose01.jsonl',log[0]['diagnostic']))[-1]['evidence']['pairs']
    for mode,event in zip(PINS,log[1:-1]):
        p=event['proof']
        demand(p['name']==mode and p['pin']==PINS[mode] and
               (p['calls'],p['files'],p['tables'])==(52,696,576),'trial')
        demand(p['groups'].keys()==expected.keys()==p['precision'].keys() and
               len(p['money'])==31 and p['money'].keys()==data.keys(),'coverage')
        for k,(weight,*groups) in p['groups'].items():
            record=p['precision'][k]
            if mode!='matrix':
                demand(weight==0 and all(x is None for x in record.values()),'no evidence')
                continue
            demand(weight>=150 and len(groups)==2 and
                   all(x['dates']>=30 and x['tickers']==5 and x['n']>=weight for x in groups),'support')
            main,local=expected[k]
            scale=Fraction(2000/2001)
            demand(ratio(record['ratio'])==main/scale and ratio(record['exact'])==local/scale,
                   ('comparison',k))
            fresh=ratio(record['fresh'])
            def shift(key):
                a,b=map(ratio,record[key])
                return b-a
            demand(main/scale-fresh==shift('prefix') and fresh-local/scale==shift('within'),'shifts')
            demand(record['agreement']==(record['sign']==record['fresh_sign']==record['exact_sign']),
                   'agreement')
        if mode=='matrix':
            demand(all(data[k]['common']==v[0] for k,v in p['money'].items()),'intersection')
    print('matched comparisons',len(expected))


def placement(plan,pin):
    demand(re.fullmatch('[a-f0-9]{64}',pin),'placement SHA')
    log = lines(read(SOURCE/'place01.jsonl',pin))
    demand([r['event'] for r in log]==['START']+['ROLE_START','ROLE_END']*2+['SUCCESS']
           and all(x['calls']==0 for x in log) and log[0]['name']=='placement504_01'
           and log[0]['pin']==FORECAST,'placement')
    demand(log[0]['code']==digest(b'|'.join(read(SOURCE/k) for k in ('forecast.py','place.py'))),'code')
    for i,role in enumerate(ROLES):
        folder = BASE/'placement504_01'/role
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
        demand(len(files)==end['count']==288 and 0<end['measured']<=end['charged']<GIB and
               digest(json.dumps(files,sort_keys=True).encode())==end['files'],'storage')
        print(role,'placed',end['charged'])


if __name__=='__main__':
    demand(len(sys.argv)==2 and sys.argv[1]==PLACEMENT,'placement SHA required')
    trials()
    coverage(consistency())
    placement(estimate(),PLACEMENT)
