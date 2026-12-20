"""Audit only the authorized S5-06 artificial disk trial, its meters and its budget."""
from io import BytesIO
import json
import sys
import pyarrow.parquet as pq

from audit_s506_matrix import BASE, HERE, ROLES, GIB, MIB, signature, digest, demand, lines, read, verify
from audit_s506_prefix import trials
from audit_s506_plan import SOURCE, STOP, SCHEMA, FORECAST, estimate

BUDGET='306aa4460dca9c24c3e46ff53e8037ccaa8e4e0c25ba25d40864c59ba7edb898'
C131='ed99b8eb857af7f24549fb2e64f808a5d03a4dc7486c041e93a5c73740847161'
SLOT=262144
META=16384
SAFETY=SLOT+2*META
HOLD=10*GIB
VOLUME='placement506_01'
PLACEMENT='dbbbcce2710083b222aad5330e73e83d5a9722df8a8a02b650a8f58637c52ddc'
FIELDS='time_ns phase free fall observed estimate logical remaining charge physical cause'.split()


def expected(items):
    """State at each meter call, before debiting any requested operation."""
    yield META,0,0,0
    yield META,0,0,SLOT+META
    est,logical=SAFETY,SLOT
    yield est,logical,0,0
    remaining=8*MIB+sum(item['charge'] for item in items)
    yield est,logical,remaining,0
    for item in items:
        cost=item['charge']
        remaining-=cost
        yield est,logical,remaining,0
        yield est,logical,remaining,cost
        est+=cost
        logical+=item['size']
        yield est,logical,remaining,0
    yield est,logical,remaining,0


def meters(begin,end,items,role):
    pending=GIB if role=='author' else 0
    demand(begin['role']==end['role']==role and begin['pending']==pending and
           begin['free']>HOLD+pending+GIB+16*MIB,'role scope')
    readings=end['readings']
    steps=list(expected(items))
    demand(end['fields']==FIELDS and signature(readings)==end['meter_sha'] and
           len(readings)==len(steps),'meter signature')
    last,loss,previous=0,0,end['initial']
    headroom=GIB
    for i,(row,step) in enumerate(zip(readings,steps)):
        ts,phase,free,fall,amount,est,logical,remaining,charge,physical,cause=row
        demand((est,logical,remaining,charge)==step and physical==charge,'write order')
        demand(ts>=last and free>=0 and fall==max(previous-free,0),'free space')
        loss+=fall
        demand(amount==loss,'accumulation')
        if i:
            demand((phase,cause)==('CHECK','PASS'),'admission')
            allowance=SAFETY+remaining+charge
            headroom=min(headroom,GIB-allowance-max(est,amount))
            demand(headroom>=0 and free>=HOLD+pending+allowance,'quota')
        else:
            demand(free==previous and (phase,cause)==('INITIAL','OBSERVE'),'start')
        last,previous=ts,free
    demand((end['estimate'],end['logical'],end['remaining'],0)==steps[-1]
           and end['measured']==loss and end['free']==previous
           and end['charged']==max(end['estimate'],loss),'final account')
    return headroom


def contents(folder,specs,items,end):
    files={}
    allocated=0
    for spec,item in zip(specs,items):
        name=spec[0]+'__'+spec[1]+'.parquet'
        demand('/' not in name and name not in files,'file name')
        path=folder/name
        raw=read(path,item['sha'])
        table=pq.ParquetFile(BytesIO(raw))
        demand(len(raw)==item['size'] and table.metadata.num_rows==item['rows'] and
               [[f.name,str(f.type),f.nullable] for f in table.schema_arrow]==spec[3],'metadata')
        allocated+=path.stat().st_blocks*512
        files[name]=item['sha']
    demand({p.name for p in folder.iterdir()}==set(files)|{'emergency.bin'} and
           read(folder/'emergency.bin')==bytes([0xA5])*SLOT,'inventory or emergency')
    demand(len(files)==end['count']==288 and
           digest(json.dumps(files,sort_keys=True).encode())==end['files'],'inventory hash')
    return allocated


def audit(pin):
    demand(pin==PLACEMENT,'placement SHA')
    events=lines(read(SOURCE/'place01.jsonl',pin))
    demand([r['event'] for r in events]==['START']+['ROLE_START','ROLE_END']*2+['SUCCESS']
           and not any(r['calls'] for r in events),'placement sequence')
    start=events[0]
    demand(start['act']==BUDGET and start['pin']==FORECAST and start['prior']==STOP and
           start['diagnostic']==SCHEMA and start['budget']==C131 and start['name']==VOLUME,'pins')
    demand(start['limit']==GIB and start['reserve']==HOLD and start['free']>HOLD+2*GIB+16*MIB
           and events[-1]['free']>=HOLD,'limits')
    read(HERE/'S5_BUDGET06.md',BUDGET)
    read(HERE.parents[3]/'PhD_Vol_trading_gl3v_diap/docs/plany/diap/krugi/c131_budget.py',C131)
    plan=estimate()
    additions={'s506/'+f for f in ('place.py','test_place_s506.py','PLACE.md')}
    demand(set(start['code'])==set(plan[0]['code'])|additions and
           plan[0]['code'].items()<=start['code'].items(),'code list')
    for k,h in start['code'].items():
        read(SOURCE.parent/k,h)
    demand({p.name for p in (BASE/VOLUME).iterdir()}==set(ROLES),'role folders')
    for i,role in enumerate(ROLES):
        begin,end=events[1+2*i:3+2*i]
        desc,measured=plan[1+2*i:3+2*i]
        items=measured['items']
        margin=meters(begin,end,items,role)
        allocated=contents(BASE/VOLUME/role,desc['specs'],items,end)
        print(role,'files',end['count'],'blocks',allocated,'readings',len(end['readings']),
              'observed',end['measured'],'charged',end['charged'],'minimum remaining',margin)


if __name__=='__main__':
    demand(sys.argv[1:]==[PLACEMENT],'one fixed SHA required')
    trials()
    verify()
    audit(sys.argv[1])
