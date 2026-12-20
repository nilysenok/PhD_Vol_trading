"""Measure memory-only stress payloads using authenticated artificial S5-05 schemas."""
from pathlib import Path
import re
import shutil
import sys
import time

import numpy as np
from types import SimpleNamespace
import pyarrow as pa
import pyarrow.parquet as pq

from candidate.load import generator as original,SERVICE,SAFETY,META,GIB,SCRIPT,payload
from control05_scores import emit
from r05_adapter import HERE,require
from r05_replay import TEMP,ROLES,sha
from s505.pack import NAMES,limit
from s505.reader import inspect
from s505.smoke import checked_bytes,digest,parse_entry,inventory,freeze

ROOT=TEMP/'candidate505_matrix_01'
PIN='92e2bbc8946519aa2ab79e5f90070b840ae17fa256f4521dcf0d921f4cf8de8e'
HOME=HERE/'s505'


def generator():
    base=original()
    def column(col,kind,n,seed,table):
        rng=np.random.default_rng(seed)
        if table=='context' and col in ('missing','zero','bans','dips'):
            return rng.integers(0,128 if col=='dips' else 32768,n,dtype=kind)
        if table=='requests':
            if col=='full_chain':
                return np.asarray(
                    [rng.bytes(32).hex() for _ in range(n)],object)
            labels={
                'kind':['FIRST','AGAIN','NIGHT'],
                'activation':['','CANCEL','CONFIRM','NO_CONFIRM','BAN_CONFIRM'],
                'state':['','X','Y'],
                'result':['CLOSED','BAN','LATE_EXIT','EXPIRED','NO_CONFIRM','FILTER','CANCEL',
                          'BAN_CONFIRM','BAN_DECISION','CENSORED','FORCED_OVERNIGHT','NIGHT_LOCK',
                          'INCOMPLETE','NO_STATE','OCCUPIED','RESERVED'],
                'obstacles':['|'.join(t for j,t in enumerate(('NO_STATE','INCOMPLETE','RESERVED',
                             'OCCUPIED','NIGHT_LOCK','BAN_DECISION')) if i&(1<<j)) for i in range(64)]}
            if col in labels:
                return rng.choice(np.asarray(labels[col],object),n)
        return base.column(col,kind,n,seed,table)
    return SimpleNamespace(column=column,market=base.market)


def synthetic(role):
    log=checked_bytes(ROOT/'wave.jsonl')
    require(digest(log)==PIN and role in ROLES,'matrix proof')
    journal=[parse_entry(b) for b in log.splitlines()]
    require(len(journal)==62 and journal[0]['sources']==freeze() and
            journal[-1]['status']=='SUCCESS','matrix status')
    start=1+30*ROLES.index(role)
    entries=journal[start:start+30]
    base=ROOT/role
    require(all(e['role']==role for e in entries) and
            entries[-1]['files']==inventory(base),'matrix inventory')
    published,_=inspect(base,'matrix',role,entries[1]['proof'],entries[3:-1])
    return published


def specs(role):
    source=synthetic(role)
    parts=[]
    for name in NAMES:
        for kind,info in sorted(source[name]['artifacts'].items()):
            blob=checked_bytes(ROOT/role/'selected'/info['path'])
            require(digest(blob)==info['sha256'],'table digest')
            schema=pq.ParquetFile(pa.BufferReader(blob)).schema_arrow
            columns=[[field.name,str(field.type),field.nullable] for field in schema]
            require(all(t!='null' for _,t,_ in columns),'unexercised schema '+name+'/'+kind)
            parts.append((name,kind,limit(name,kind),columns))
    require(len(parts)==288,'unexpected table inventory')
    return parts


def measure(log,mod,role):
    start=time.monotonic()
    block=shutil.disk_usage(TEMP)
    require(block.free>5*GIB,'separate S6 reserve')
    import os
    unit=os.statvfs(TEMP).f_frsize
    shape=specs(role)
    emit(log,'SCHEMA',role=role,specs=shape,rows=sum(s[2] for s in shape),block=unit)
    items=[]
    for spec in shape:
        name,kind,n,_=spec
        blob=payload(mod,spec)
        full=(len(blob)+unit-1)//unit*unit+META
        items.append(dict(name=name,kind=kind,rows=n,sha=digest(blob),charge=full,size=len(blob)))
        del blob
    charge=sum(x['charge'] for x in items)+SERVICE+SAFETY
    emit(log,'MEASURED',role=role,items=items,charge=charge,seconds=time.monotonic()-start)
    return charge


def pins():
    return {str(p.relative_to(HERE)):sha(p) for p in (Path(__file__),HERE/'candidate/load.py',
            HOME/'pack.py',HOME/'reader.py',HOME/'storage.py',HOME/'smoke.py')}


def run(number):
    require(re.fullmatch('[0-9]{2}',number) and number!='00' and TEMP.resolve()==TEMP,'scope')
    log=HOME/('estimate'+number+'.jsonl')
    methods=pins()
    emit(log,'START',code=methods,source=PIN,generator=SCRIPT,limit=GIB,service=SERVICE,safety=SAFETY)
    try:
        mod=generator()
        amounts=[]
        for role in ROLES:
            value=measure(log,mod,role)
            amounts.append(value)
            print(role,value,flush=True)
        require(methods==pins(),'source drift')
        status='FITS' if max(amounts)<=GIB else 'OVER_LIMIT'
        emit(log,status,charges=amounts)
        print(status,sha(log))
    except BaseException as exc:
        emit(log,'ERROR',reason=repr(exc))
        raise


if __name__=='__main__':
    run(sys.argv[1])
