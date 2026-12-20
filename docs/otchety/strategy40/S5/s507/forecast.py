"""One synthetic size estimate. Read only authenticated schemas, never decode a column."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import json
import os
import shutil
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from candidate.load import generator as original,SERVICE,SAFETY,META,GIB,SCRIPT,payload
from control05_scores import emit
from r05_adapter import HERE,require
from r05_replay import TEMP,ROLES,sha
from s507.pack import NAMES
from s507.pack import limit,DAYS,R
from s507.reader import inspect
from s507.smoke import checked_bytes,digest,parse_entry,inventory,freeze
from s507.storage import packed
from s507.schema import DAY

HOME=HERE/'s507'
SOURCES={'matrix_01':'f00b9cc1c996da4c439403ee0dc9e115c6ce20b17a6d42ce74d03a25a8b12349',
         'positive_01':'edbc9ecee086dfe10b3dd0ced740b1e574834ff956a723f9008bcf69d03a81c1'}
BIND='66cd6e7614460074300972920de99ae693b36c89a9c5a913777a590abec88859'
RESERVE=9*GIB


def facts(rng,days,n):
    # Populate every variable portion. The histories are independent synthetic strings.
    # This stresses storage only. These rows are neither market bars nor decision records.
    rows=[]
    for i in range(n):
        nums=iter(rng.integers(10**16,10**17,196).tolist())
        def number():
            return f'{next(nums)}/{next(nums)}'
        def span():
            return [number(),number(),number(),*sorted(rng.integers(0,DAYS*144,5).tolist())]
        dates=iter(rng.choice(days,60).tolist())
        windows=[[[next(dates) for i in range(m)],rng.integers(1,48,m).tolist(),span()]
                 for m in (5,23,5,23)]
        signs=rng.integers(-1,2,(9,60)).tolist()
        flags=rng.integers(0,64,(9,8)).tolist()
        observations=[[*v,s,True] for v,s in zip(flags,signs)]
        doc=[[next(dates),next(dates)],[next(dates),next(dates)],[span(),span()],[47,47],windows,
             63,0,36000000000,[number(),number()],[number() for k in range(60)],
             [number() for k in range(6)],0,[number() for k in range(9)],observations,
             [[number(),True] for k in range(3)],list(DAY)]
        rows.append(json.dumps(doc,separators=(',',':')))
    return np.asarray(rows,object)


def generator():
    base=original()
    days=np.datetime_as_string(np.arange(np.datetime64('2014-01-01'),np.datetime64('2021-12-31')))
    require(len(days)==DAYS,'calendar bounds')
    def column(col,kind,n,seed,table):
        rng=np.random.default_rng(seed)
        if table in ('context','opportunity') and col=='date':
            return rng.choice(days,n).astype(object)
        if table=='context' and col=='facts':
            require(kind=='string','context type')
            return facts(rng,days,n)
        if table=='requests':
            if col=='full_chain':
                return np.asarray([rng.bytes(32).hex() for _ in range(n)],object)
            if col=='kind':
                return rng.choice(np.asarray(['DAY','NIGHT'],object),n)
            if col=='result':
                labels=('PENDING CLOSED EXPIRED LATE_EXIT FORCED_OVERNIGHT CENSORED '
                        'OCCUPIED NIGHT_LOCK RESERVED SPENT BAN').split()
                return rng.choice(np.asarray(labels,object),n)
        return base.column(col,kind,n,seed,table)
    return SimpleNamespace(column=column,market=base.market)


def footer(blob):
    f=pq.ParquetFile(pa.BufferReader(blob))
    schema=f.schema_arrow
    meta=json.loads(schema.metadata[b'pandas'])
    pandas={q['field_name']:[q['pandas_type'],q['numpy_type']] for q in meta['columns']}
    fields=[]
    for i,field in enumerate(schema):
        q=f.schema.column(i)
        require(q.name==field.name and q.name in pandas,'nonflat schema')
        fields.append([field.name,str(field.type),field.nullable,q.physical_type,
                       str(q.logical_type),q.converted_type,*pandas[field.name]])
    require(len(fields)==f.metadata.num_columns==len(pandas),'unexpected field layout')
    return f.metadata.num_rows,fields


def scan(source,role,schemas):
    root=TEMP/('candidate507_'+source)
    require(source in SOURCES and role in ROLES and root.resolve()==root,'scope')
    raw=checked_bytes(root/'wave.jsonl')
    require(digest(raw)==SOURCES[source],'publication proof')
    rows=[parse_entry(b) for b in raw.splitlines()]
    mode=source.split('_')[0]
    require(len(rows)==62 and rows[0]['sources']==freeze() and rows[0]['mode']==mode and
            rows[-1]['status']=='SUCCESS','status')
    require(digest(packed(rows[0]['sources']))==BIND and rows[0]['calls_R']==0,'pair method')
    j=1+30*ROLES.index(role)
    entries=rows[j:j+30]
    base=root/role
    require(all(e['role']==role for e in entries) and entries[-1]['files']==inventory(base),'inventory')
    views,_=inspect(base,mode,role,entries[1]['proof'],entries[3:-1])
    panel={}
    for name in NAMES:
        for kind,info in sorted(views[name]['artifacts'].items()):
            blob=checked_bytes(base/'selected'/info['path'])
            require(digest(blob)==info['sha256'],'table digest')
            n,fields=footer(blob)
            require(n==info['rows'] and [x[0] for x in fields]==info['columns'],'manifest columns')
            index=digest(packed(fields))
            require(schemas.setdefault(index,fields)==fields,'schema index')
            panel[name+'/'+kind]=dict(sha=info['sha256'],rows=n,schema=index,empty=n==0)
    require(len(panel)==288,'expected 288')
    return panel


TRADES={'trades','best5_ranking','best5_selected'}
TYPES=dict(ticker='string',storona='string',prichina='string',vhod='timestamp[ns]',
           vyhod='timestamp[ns]',barov='int64')
def choose(role,key,counts,m,p):
    require(role in ROLES and len(counts)==2 and all(type(n) is int and n>=0 for n in counts)
            and max(counts)>0,'no nonempty witness')
    require(len(m)==len(p)>0 and all(len(x)==8 for x in m+p) and
            len({x[0] for x in m})==len(m) and
            all(a[0]==b[0] and type(a[2]) is bool and a[2] is b[2] for a,b in zip(m,p)),
            'order or nullability changed')
    if min(counts):
        require(m==p,'two populated schemas disagree')
    empty,chosen=(m,p) if not counts[0] else (p,m)
    changes=[]
    for a,b in zip(empty,chosen):
        require(b[1]!='null' and b[4]!='Null','untyped witness')
        if a==b:
            continue
        if a[1]=='double':
            require(role=='author' and key.split('/')[1] in TRADES and TYPES.get(a[0])==b[1]
                    and a[3:5]==['DOUBLE','None'],'unexpected numeric column')
        else:
            require(a[1]=='null' and a[3:5]==['INT32','Null'],'unexplained type difference')
        changes.append([a[0],a[1],b[1]])
    if not min(counts):
        expect=set(TYPES) if role=='author' and key.split('/')[1] in TRADES else set()
        require(changes and {v[0] for v in changes if v[1]=='double'}==expect,'unexpected empty schema')
    return [v[:3] for v in chosen],changes


def bounds(name,kind):
    count=R*(1+int(name.startswith('E_') and name!='E_REF'))
    maximum=limit(name,kind)
    if kind in ('cash','requests','trades','best5_ranking'):
        require(maximum==count,'entry ceiling')
    if kind in ('transitions','ledger'):
        require(maximum==2*count,'transition ceiling')
    return maximum


def specs(role):
    schemas={}
    left,right=(scan(source,role,schemas) for source in SOURCES)
    require(left.keys()==right.keys(),'different addresses')
    parts,proof=[],[]
    for key,a in left.items():
        name,k=key.split('/')
        b=right[key]
        columns,changed=choose(role,key,(a['rows'],b['rows']),schemas[a['schema']],schemas[b['schema']])
        n=bounds(name,k)
        require(n>=max(a['rows'],b['rows']),'size')
        if k in ('cash','requests','context'):
            required={'cash':['chain','binary'],'requests':['full_chain','string'],'context':['facts','string']}[k]
            require(required in [q[:2] for q in columns],'missing cash chain or prefix')
        parts.append((name,k,n,columns))
        proof.append([name,k,a['sha'],a['rows'],b['sha'],b['rows'],
            'matrix_01' if a['rows'] else 'positive_01',changed,a['schema'],b['schema']])
    return parts,proof,schemas


def space():
    free=shutil.disk_usage(TEMP).free
    require(free>3*GIB+RESERVE,'disk headroom')
    return free


def measure(log,mod,role):
    started=time.monotonic()
    unit=os.statvfs(TEMP).f_frsize
    shape,proof,schemas=specs(role)
    emit(log,'SCHEMA',role=role,specs=shape,rows=sum(s[2] for s in shape),
         block=unit,bindings=proof,substitutions=sum(len(z[7]) for z in proof),schemas=schemas,free=space())
    items=[]
    for spec in shape:
        name,kind,n,_=spec
        blob=payload(mod,spec)
        full=(len(blob)+unit-1)//unit*unit+META
        items.append(dict(name=name,kind=kind,rows=n,sha=digest(blob),charge=full,size=len(blob)))
        del blob
    charge=sum(x['charge'] for x in items)+SERVICE+SAFETY
    emit(log,'MEASURED',role=role,items=items,charge=charge,seconds=time.monotonic()-started,free=space())
    return charge


def pins():
    modules=['forecast.py','test_forecast_s507.py','FORECAST.md','pack.py','reader.py',
             'meter.py','storage.py','smoke.py','schema.py']
    return {str(p.relative_to(HERE)):sha(p) for p in (HERE/'candidate/load.py',*(HOME/k for k in modules))}


def run(number):
    log=HOME/'estimate01.jsonl'
    require(number=='01' and TEMP.resolve()==TEMP and not os.path.lexists(log),'fresh attempt')
    methods=pins()
    emit(log,'START',code=methods,sources=SOURCES,method=BIND,generator=SCRIPT,limit=GIB,service=SERVICE,
         safety=SAFETY,meta=META,reserve=RESERVE)
    try:
        space()
        require(digest(packed(freeze()))==BIND,'source pin')
        mod=generator()
        amounts=[]
        for role in ROLES:
            value=measure(log,mod,role)
            amounts.append(value)
            print(role,value,flush=True)
        require(methods==pins(),'source drift')
        status='FITS' if max(amounts)<=GIB else 'OVER_LIMIT'
        emit(log,status,charges=amounts,free=space())
        print(status,sha(log))
    except BaseException as exc:
        emit(log,'ERROR',reason=repr(exc))
        raise


if __name__=='__main__':
    run(sys.argv[1])
