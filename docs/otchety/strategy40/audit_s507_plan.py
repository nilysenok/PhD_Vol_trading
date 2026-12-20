"""Independently verify using synthetic headers and previously signed identities only."""
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
import json
import os
import re
import sys

import pyarrow.parquet as pq

from audit_c131 import HERE, demand, lines, read
from audit_s507 import BASE, PINS, METHOD, ORDER, ROLES, ORIGIN, digest, signature
from audit_s506_plan import GENERATOR, fields, previous, GIB

FORECAST='b2d35f84ee9963a5c45e13b058b7ddcd8ca9d898a5031a92552dcac4a036cfe8'
CODE='4c64f2c18a368dfd1f42f4029d75d872241350e51ea627516139e972e14df752'
MODES=('matrix','positive')


def limits():
    expected={}
    for book in ORDER:
        ref=book if book in ('E_REF','REF118') else 'E_Q' if book.startswith('E_') else 'Q'
        expected.update({(book,k):size for (b,k),size in previous().items() if b==ref})
    demand(len(expected)==288 and sum(expected.values())==201242944,'upper bounds')
    return expected


def headers(mode,role):
    root=BASE/('candidate507_'+mode+'_01')
    stream=lines(read(root/'wave.jsonl',PINS[mode]))
    demand(len(stream)==62 and stream[-1]['status']=='SUCCESS' and stream[0]['calls_R']==0
           and signature(stream[0]['sources'])==METHOD,'synthetic')
    j=1+30*ROLES.index(role)
    inv=stream[j+29]['files']
    demand(stream[j+29]['role']==role and len(inv)==348,'inventory')
    for i,book in enumerate(ORDER):
        action=stream[j+i+3]['start']
        demand(action['name']=='S5-07:'+book and re.fullmatch('[a-f0-9]{32}',action['attempt_id']),'ID')
        prefix='selected/id_'+action['name'].encode().hex()+'_'+action['attempt_id']+'/primary/'
        for key,pin in inv.items():
            if not (key.startswith(prefix) and key.endswith('.parquet')):
                continue
            kind=key[len(prefix):-8]
            demand(re.fullmatch('[a-z0-9_]+',kind),'kind')
            f=pq.ParquetFile(BytesIO(read(root/role/key,pin)))
            types=json.loads(f.schema_arrow.metadata[b'pandas'])['columns']
            raw={x['field_name']:[x['pandas_type'],x['numpy_type']] for x in types}
            cols=[]
            for n,col in enumerate(f.schema_arrow):
                t=f.schema.column(n)
                demand(col.name==t.name and t.name in raw,'metadata')
                cols.append([t.name,str(col.type),col.nullable,t.physical_type,
                             str(t.logical_type),t.converted_type,*raw[t.name]])
            demand(len(cols)==len(raw)==len(types)==f.metadata.num_columns,'field count')
            yield (book,kind),(pin,f.metadata.num_rows,cols)


def costs(items,block):
    demand(block==4096 and len(items)==288,'capacity')
    subtotal=2**24+294912
    for v in items:
        n=v['size']
        demand(type(n) is int and n>0 and re.fullmatch('[a-f0-9]{64}',v['sha']),'bytes')
        charge=((n+block-1)//block)*block+16384
        demand(v['charge']==charge,'charge')
        subtotal+=charge
    return subtotal


def check(role,desc,measured):
    a,b=[dict(headers(mode,role)) for mode in MODES]
    exp=limits()
    demand(set(exp)==set(a)==set(b),'address set')
    items=measured['items']
    demand(desc['role']==measured['role']==role and
           len(desc['specs'])==len(desc['bindings'])==len(items)==288,'role')
    demand({(r['name'],r['kind']):r['rows'] for r in items}==exp and
           desc['rows']==sum(exp.values()),'shape')
    pair,changes=Counter(),Counter()
    schemas={}
    for spec,binding,r in zip(desc['specs'],desc['bindings'],items):
        key=r['name'],r['kind']
        h1,n1,c1=a[key]
        h2,n2,c2=b[key]
        demand(min(n1,n2)>=0 and 0<max(n1,n2)<=exp[key],'available example')
        pair[f'{int(bool(n1))}{int(bool(n2))}']+=1
        full,alt=(c1,c2) if n1 else (c2,c1)
        edits=fields(role,key[1],alt,full)
        demand(bool(edits)==(min(n1,n2)==0),'populated fields')
        changes.update(('positive/' if n1 else 'matrix/')+e[1] for e in edits)
        s1,s2=signature(c1),signature(c2)
        schemas.update({s1:c1,s2:c2})
        src='matrix_01' if n1 else 'positive_01'
        demand(binding==[*key,h1,n1,h2,n2,src,edits,s1,s2] and
               spec==[*key,exp[key],[c[:3] for c in full]],'exact headers')
    demand(schemas==desc['schemas'] and sum(changes.values())==desc['substitutions'],'all schemas')
    cost=costs(items,desc['block'])
    demand(cost==measured['charge']<GIB,'space')
    return dict(role=role,changed=dict(changes),populated=dict(pair),charge=cost,remain=GIB-cost,
                rows=desc['rows'],files=288)


def estimate(log):
    seq=lines(read(ORIGIN/'estimate01.jsonl',FORECAST))
    demand([r['event'] for r in seq]==['START','SCHEMA','MEASURED','SCHEMA','MEASURED','FITS']
           and not any(r['calls'] for r in seq),'events')
    h=seq[0]
    demand(h['sources']=={k+'_01':PINS[k] for k in MODES} and h['method']==METHOD
           and h['generator']==GENERATOR and signature(h['code'])==CODE,'provenance')
    demand(tuple(h[k] for k in ['limit','reserve','safety','service','meta'])==
           (GIB,9*GIB,294912,2**24,16384),'scope')
    for file,pin in h['code'].items():
        read(ORIGIN.parent/file,pin)
    for i,role in enumerate(ROLES):
        result=check(role,*seq[1+2*i:3+2*i])
        demand(result['charge']==seq[-1]['charges'][i],'terminal')
        log('ROLE',**result)
    return seq


def run(name):
    demand(re.fullmatch('s507_plan_[0-9]{2}[.]jsonl',name),'name')
    with (HERE/name).open('x') as out:
        def entry(event,**items):
            print(json.dumps(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),
                                  **items),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        entry('START',inputs=[FORECAST,*[PINS[k] for k in MODES]],code=digest(read(HERE/'audit_s507_plan.py')))
        try:
            estimate(entry)
        except BaseException as e:
            entry('STOP',error=repr(e)[:160])
            raise
        entry('PASS',verified=1152)


if __name__=='__main__':
    run(sys.argv[1])
