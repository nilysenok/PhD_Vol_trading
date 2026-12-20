"""Verify S5-02 pair and study receipts. No calls to the strategy or decoding of trade tables."""
from io import BytesIO
import json
import re
import sys

import pyarrow.parquet as pq

from audit_s5ctrl import PAIR as CONTROL
from audit_s502 import BASE, BOOKS, HERE, PINS, ROLES, demand, digest, lines, read
from audit_s502_run import CHECK, decode, walk

MIB = 1024**2
FOLDER = HERE/'S5/study02'
WITNESS = {
    'num':'02',
    'cash':'ae49fe41aa66c1862226d6060144220940ea73001f7ef96280abf0483b4298b5',
    'positive':'b006eae183e01662ea76dc51f6d13e83bfa10e2cc00a0deea3d6f12ddca669b3',
    'matrix':'70f4bf00c94c43206509f0add385f838b0dc5f36ba6866042677c82ed79ff333',
}
FIELDS = set(('availability clock composition dd delay differences dividends exclusions funds funnel hours '
              'intersections loss_pairs maxT moves opportunity previous rights risk scores season slices '
              'support tail ticker_year trades units votes').split())
STEPS = ['input',*BOOKS,'comparisons']


def metrics(result):
    ref = result['ref']
    demand(0<=result['maximum']<=2e-12 and ref['max_abs_table_delta']==0
           and ref['tables']==20 and set(result['roles'])==set(ROLES),'REF')
    for role in ROLES:
        pins = result['roles'][role]
        demand(len(pins)==17 and all(re.fullmatch('[a-f0-9]{64}',v) for v in pins.values()),'pins')
    books = result['books']
    demand(set(books)==set(BOOKS[1:]),'book names')
    for book in books.values():
        n,k = book['trades'],book['removed']
        demand(type(n) is type(k) is int and 0<=k<=n,'removals')
    demand(result['execution']['buys']==books['E_REF']['trades'],'resized REF')
    return dict(books=len(books),maximum=result['maximum'],execution=result['execution'],ref=ref)


def comparison(count,pair):
    act = decode(read(HERE/'S502_COUNT_01.json',count))
    runs = {e['role']:e['receipt'] for e in act['publications']}
    grants = {e['role']:e['grant'] for e in act['publications']}
    check = walk([runs[r] for r in ROLES])
    demand(dict(check,event='PASS')==act and check['N']==20672,'count')
    raw = read(HERE/'S502_pair_01.json')
    spec = dict(decision='GO',role='pair',round='S502',attempt='01',calls=0,counters=[9539,11133],
                proof_sha256=CHECK,queue_sha256=digest(read(HERE/'S502_RELEASE.md')),
                cutoff='2021-12-30',out='data/run/strategy40/S5/S502_pair_01.jsonl',runs=runs)
    demand(json.dumps(decode(raw),sort_keys=True)==json.dumps(spec,sort_keys=True),'pair grant')
    head,tail = lines(read(BASE/'S502_pair_01.jsonl',pair))
    demand(head['status']=='START' and tail['status']=='SUCCESS' and head['pair']==digest(raw)
           and head['proof']==CHECK and head['grants']==[grants[r] for r in ROLES]
           and head['calls']==tail['calls']==0,'pair')
    result = tail['result']
    prior = lines(read(HERE/'S5/pair05_01.jsonl',CONTROL))[-1]['result']
    demand(result['roles']==prior['hashes'] and prior['ref']==dict(**result['ref'],**result['execution']),
           'S5CTRL drift')
    print(metrics(result))
    return dict(round='S502',mode='R',attempt='01',audit='01',approval='GO',calls=0,proof=CHECK,
                witness=WITNESS,pair=pair,runs=runs,count=count,grants=grants,pair_grant=digest(raw))


def study(mode,num,sha,prior,pin,approval,code):
    name = f'study502_{mode}_{num}'
    entries = lines(read(FOLDER/(name+'.jsonl'),sha))
    first,end = entries[0],entries[-1]
    demand([r['event'] for r in entries]==['START']+(['STEP']*22+['PUBLISHED'])*2+['SUCCESS']
           and all(r['calls']==0 for r in entries),'audit order')
    demand(first['mode']==mode and first['num']==num and first['pin']==pin and first['approval']==approval
           and first['bound']==64*MIB and first['reserve']==(1024 if mode=='R' else 3328)*MIB,'scope')
    demand(first['code']==code and set(end['maximum'])==FIELDS
           and all(0<=v<=2e-12 for v in end['maximum'].values()),'comparison')
    root = BASE/name
    demand(set(p.name for p in root.iterdir())==set(ROLES),'roles')
    size = prior+MIB
    layouts = []
    for i,role in enumerate(ROLES):
        steps = entries[1+23*i:24+23*i]
        demand(all(r['role']==role for r in steps) and [r['book'] for r in steps[:-1]]==STEPS,'steps')
        pub = steps[-1]
        folder = root/role
        demand(set(pub['files'])==FIELDS and set(p.name for p in folder.iterdir())==
               {key+'.parquet' for key in FIELDS},'tables')
        layout = {}
        for key,f in pub['files'].items():
            buf = read(folder/(key+'.parquet'),f['sha256'])
            demand(f['bytes']==len(buf)<=f['charged'] and pq.read_metadata(BytesIO(buf)).num_rows
                   ==f['rows'],'size or footer')
            layout[key] = f['rows']
            size += f['charged']
        layouts.append(layout)
        demand(pub['charged']==size,'publication cost')
    demand(size==end['total']==prior+end['charged']<=64*MIB and layouts[0]==layouts[1],'totals')
    print(mode,dict(files=2*len(FIELDS),rows=sum(layout.values()),total=size,
                    maximum=max(end['maximum'].values())))
    return size


def fixtures():
    total = MIB
    code = lines(read(FOLDER/'study502_cash_02.jsonl',WITNESS['cash']))[0]['code']
    for mode,pin in PINS.items():
        log = lines(read(BASE/f'candidate502_{mode}_01/wave.jsonl',pin))
        metrics(log[-1]['result'])
        total = study(mode,'02',WITNESS[mode],total,pin,None,code)
    return code


if __name__=='__main__':
    action,*args = sys.argv[1:]
    demand(all(re.fullmatch('[a-f0-9]{64}',v) for v in args),'SHA')
    if action=='fixtures' and not args:
        fixtures()
    elif action=='pair' and len(args)==2:
        comparison(*args)
    elif action=='study' and len(args)==4:
        count,pair,grant,receipt = args
        expected = comparison(count,pair)
        demand(decode(read(FOLDER/'act01.json',grant))==expected,'study grant')
        study('R','01',receipt,0,grant,expected,fixtures())
    else:
        raise ValueError('fixtures | pair COUNT PAIR | study COUNT PAIR ACT RECEIPT')
