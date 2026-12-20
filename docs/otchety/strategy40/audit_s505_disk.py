"""Audit only the signed artificial S5-05 load and the three small pairs."""
from io import BytesIO
import json
import sys

import pyarrow.parquet as pq

from audit_c131 import HERE, demand, lines, read
from audit_s505 import BASE, GIB, PINS, ROLES, SOURCE, cash_audit, digest, trials
from audit_s505_plan import FORECAST, estimate

PLACEMENT='693d3e8484acac391c16de968cdc52a05c64fc6944a897da2b13efe705425551'
BUDGET='d84dbc86098885901cca35e212252b9880384e3cf1ed6d52c84803a35fc128ef'


def check_budget(event):
    demand(event['act']==BUDGET and event['limit']==2*GIB and event['reserve']==4*GIB
           and event['name']=='placement505_01' and event['pin']==FORECAST,'load scope')


def placement(plan,pin):
    demand(pin==PLACEMENT,'placement SHA')
    log=lines(read(SOURCE/'place01.jsonl',pin))
    demand([r['event'] for r in log]==['START']+['ROLE_START','ROLE_END']*2+['SUCCESS']
           and all(x['calls']==0 for x in log),'sequence')
    check_budget(log[0])
    read(HERE/'S5_BUDGET05.md',BUDGET)
    demand(log[0]['code']==digest(b'|'.join(read(SOURCE/k) for k in ('forecast.py','place.py'))),'code')
    for i,role in enumerate(ROLES):
        folder=BASE/log[0]['name']/role
        begin,end=log[1+2*i:3+2*i]
        demand(begin['role']==end['role']==role and begin['initial']>(8-2*i)*GIB,'space')
        files={}
        total=physical=0
        desc,measured=plan[1+2*i:3+2*i]
        for spec,item in zip(desc['specs'],measured['items']):
            key=item['name']+'__'+item['kind']+'.parquet'
            demand('/' not in key and key not in files,'file key')
            path=folder/key
            raw=read(path,item['sha'])
            table=pq.ParquetFile(BytesIO(raw))
            demand(len(raw)==item['size'] and table.metadata.num_rows==item['rows'],'table')
            demand([[f.name,str(f.type),f.nullable] for f in table.schema_arrow]==spec[3],'schema')
            total+=len(raw)
            physical+=path.stat().st_blocks*512
            files[key]=item['sha']
        demand({p.name for p in folder.iterdir()}==set(files)|{'emergency.bin'},'inventory')
        demand(total+(folder/'emergency.bin').stat().st_size==end['logical'],'logical')
        demand(physical==sum(v['charge']-16384 for v in measured['items']),'allocation')
        demand(len(files)==end['count']==288 and 0<end['measured']<=end['charged']<2*GIB and
               digest(json.dumps(files,sort_keys=True).encode())==end['files'],'charged')
        print(role,len(files),physical,end['charged'],end['charged']-measured['charge'])


if __name__=='__main__':
    demand(sys.argv[1:]==[PLACEMENT],'placement SHA required')
    trials()
    for mode in PINS:
        print(mode,dict(cash_audit(mode)['E_M']))
    placement(estimate(),PLACEMENT)
