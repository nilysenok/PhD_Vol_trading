"""One synthetic size estimate. Read only authenticated schemas, never decode a column."""
from pathlib import Path
from types import SimpleNamespace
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
from s506.pack import NAMES
from s506.pack import limit,DAYS,R
from s506.reader import inspect
from s506.smoke import checked_bytes,digest,parse_entry,inventory,freeze
from s506.matrix02 import method
from s506.storage import packed

HOME=HERE/'s506'
SOURCES={'matrix_02':'901020a3573d583ae0d24f154897b355d9a3e976f06a35f4762455c74d2e22cc',
         'positive_01':'6fd15d697c9b133eb3e2bbd130ff4a2b400926fe10efc202efe242bf1b027959'}
BIND='2d828f34bdb7c46cd29a64668d22ce5a916472627dfe7f3f447d5db261254eed'
RESERVE=9*GIB


def generator():
    base=original()
    days=np.datetime_as_string(np.arange(np.datetime64('2014-01-01'),np.datetime64('2021-12-31')))
    require(len(days)==DAYS,'calendar bounds')
    def column(col,kind,n,seed,table):
        rng=np.random.default_rng(seed)
        if table in ('context','opportunity') and col in ('date','own_e','own_f','e','f'):
            return rng.choice(days,n).astype(object)
        if table=='context' and kind in ('int32','int64'):
            sizes=dict(current=4096,zero=4096,missing=1024,above=8192,prior_u=2048,crossings=128,
                       last_f=86400,last_e=86400,open_time=36001)
            if col in sizes:
                return rng.integers(0,sizes[col],n,dtype=kind)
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


def schemas(source,role):
    root=TEMP/('candidate506_'+source)
    require(source in SOURCES and role in ROLES and root.resolve()==root,'scope')
    raw=checked_bytes(root/'wave.jsonl')
    require(digest(raw)==SOURCES[source],'publication proof')
    journal=[parse_entry(b) for b in raw.splitlines()]
    mode=source.split('_')[0]
    require(len(journal)==62 and journal[0]['sources']==freeze() and journal[0]['mode']==mode and
            journal[-1]['status']=='SUCCESS','status')
    if mode=='matrix':
        require(journal[0]['matrix02']==method() and digest(packed(method()))==BIND,'matrix method')
    start=1+30*ROLES.index(role)
    entries=journal[start:start+30]
    base=root/role
    require(all(e['role']==role for e in entries) and entries[-1]['files']==inventory(base),'inventory')
    views,_=inspect(base,mode,role,entries[1]['proof'],entries[3:-1])
    panel={}
    for name in NAMES:
        for kind,info in sorted(views[name]['artifacts'].items()):
            blob=checked_bytes(base/'selected'/info['path'])
            require(digest(blob)==info['sha256'],'table digest')
            f=pq.ParquetFile(pa.BufferReader(blob))
            columns=[[field.name,str(field.type),field.nullable] for field in f.schema_arrow]
            require(info['rows']==f.metadata.num_rows and info['columns']==[c[0] for c in columns],
                    'authenticated footer')
            panel[name,kind]=dict(sha=info['sha256'],rows=info['rows'],columns=columns)
    require(len(panel)==288,'expected 288')
    return panel


def replace_empty(a,b):
    changed=[]
    out=[]
    left,right=a['columns'],b['columns']
    require(len(left)==len(right)>0,'column count')
    require(len({x[0] for x in left})==len(left),'duplicate column')
    for (name,k,nullable),(col,v,may_null) in zip(left,right):
        require((name,nullable)==(col,may_null),'shape mismatch')
        if k=='null':
            require(a['rows']==0 and b['rows']>0 and v!='null','unknown type '+name)
            changed.append([name,k,v])
            k=v
        else:
            require(k==v or b['rows']==0 and v=='null','unequal existing type '+name)
        out.append([name,k,nullable])
    return out,changed


def bounds(name,kind):
    count=R*(1+int(name.startswith('E_') and name!='E_REF'))
    maximum=limit(name,kind)
    if kind in ('cash','requests','trades','best5_ranking'):
        require(maximum==count,'entry ceiling')
    if kind in ('transitions','ledger'):
        require(maximum==2*count,'transition ceiling')
    return maximum


def specs(role):
    left,right=(schemas(source,role) for source in SOURCES)
    require(left.keys()==right.keys(),'different addresses')
    parts,proof=[],[]
    for (name,k),a in left.items():
        b=right[name,k]
        columns,changed=replace_empty(a,b)
        n=bounds(name,k)
        require(n>=max(a['rows'],b['rows']),'size')
        if k in ('cash','requests'):
            required=['chain','binary'] if k=='cash' else ['full_chain','string']
            require(required in [q[:2] for q in columns],'missing cash chain')
        parts.append((name,k,n,columns))
        proof.append([name,k,a['sha'],a['rows'],b['sha'],b['rows'],changed])
    return parts,proof


def space():
    free=shutil.disk_usage(TEMP).free
    require(free>3*GIB+RESERVE,'disk headroom')
    return free


def measure(log,mod,role):
    started=time.monotonic()
    unit=os.statvfs(TEMP).f_frsize
    shape,proof=specs(role)
    emit(log,'SCHEMA',role=role,specs=shape,rows=sum(s[2] for s in shape),
         block=unit,bindings=proof,substitutions=sum(len(z[-1]) for z in proof),free=space())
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
    modules=['forecast.py','test_forecast_s506.py','FORECAST.md','pack.py','reader.py',
             'matrix02.py','storage.py','smoke.py','schema.py']
    return {str(p.relative_to(HERE)):sha(p) for p in (HERE/'candidate/load.py',*(HOME/k for k in modules))}


def run(number):
    log=HOME/'estimate01.jsonl'
    require(number=='01' and TEMP.resolve()==TEMP and not os.path.lexists(log),'fresh attempt')
    methods=pins()
    emit(log,'START',code=methods,sources=SOURCES,method=BIND,generator=SCRIPT,limit=GIB,service=SERVICE,
         safety=SAFETY,meta=META,reserve=RESERVE)
    try:
        space()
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
