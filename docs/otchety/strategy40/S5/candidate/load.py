"""Generate and size 203 artificial schema-stress tables in memory before any writes."""
import hashlib
from importlib.util import spec_from_file_location,module_from_spec
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from candidate.pack import BASE,NAMES,limit,sha,WEIGHT,RAW,STD,D,W,R
from control05_scores import emit
from r05_adapter import bind, require
from r05_replay import TEMP,ROLES

HERE = Path(__file__).resolve().parent
PROBE = '799cb88f05f75349f302a3f949c5bc426e8eeacf045111696a70200f880d6ceb'
SCRIPT = '061ca8679894134b507fa4b8633977437dfcb46ae1b15cf91442d071af670f16'
ENVELOPE = HERE.parents[1]/'S6/preflight/envelope.py'
GIB = 2**30
SERVICE = 16*1024**2
META = 16384
SAFETY = 262144+2*META
VECTOR = [['row','int32',True],['position','double',True]]
CASH = [['ticker','string'],['vhod','timestamp[ns]'],['before','double'],['buy','bool'],
        ['deficit','double'],['after','double'],['sequence','int64'],['sign_before','int8'],
        ['sign_after','int8'],['short','bool'],['chain','binary']]


def generator():
    require(sha(ENVELOPE.read_bytes())==SCRIPT,'generator')
    spec = spec_from_file_location('generated_only',ENVELOPE)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    require((module.RAW,module.STD,module.D,module.W,module.RW)==(RAW,STD,D,W,R),'calendar')
    return module


def specs(role):
    buf = (HERE/'probe01.jsonl').read_bytes()
    require(sha(buf)==PROBE,'probe pin')
    _,a,b,end = map(json.loads,buf.splitlines())
    report = [a,b][ROLES.index(role)]
    require(report['role']==role and report['event']=='VERIFIED' and end['event']=='SUCCESS','pack')
    pairs = []
    for key,source in report['schemas'].items():
        name,kind = key.split('/')
        fields = source['fields']
        if name!=BASE and kind=='positions':
            kind,fields = 'vector',VECTOR
        if kind=='cash':
            fields = [[*column,True] for column in CASH]
        n = limit(name,kind)
        require(n>=source['rows'],'bounds')
        pairs.append((name,kind,n,fields))
    require(len(pairs)==203 and sum(x[2] for x in pairs)==140811334,'plan')
    return sorted(pairs,key=lambda x:(NAMES.index(x[0]),x[1]))


def data(mod,spec):
    name,kind,n,fields = spec
    seed = int(sha((name+'/'+kind).encode())[:8],16)
    rng = np.random.default_rng(seed)
    if kind=='vector':
        return pd.DataFrame(dict(row=np.arange(n,dtype='int32'),
                                 position=rng.integers(0,2,n,dtype=np.int8).astype(float)*WEIGHT))
    columns = {}
    basis = mod.market(n,seed,False) if kind in ('positions','source_native') else {}
    for i,(column,dtype,_) in enumerate(fields):
        if column in basis:
            values = basis[column]
            if column=='minute':
                values = values.astype(dtype)
        elif column=='stats':
            def stats():
                return json.dumps(dict(bars=rng.integers(0,RAW//17,82).tolist(),
                     z=[float(z).hex() for z in rng.uniform(10,1000,82)],
                     **{k:str(int(rng.integers(-10**9,10**9))) for k in 'ABF'}),
                     sort_keys=True,separators=(',',':'))
            values = np.asarray([stats() for j in range(n)],object)
        elif column=='chain':
            values = np.asarray([rng.bytes(32) for _ in range(n)],object)
        else:
            values = mod.column(column,dtype,n,seed+i,kind)
        columns[column] = values
    return pd.DataFrame(columns,copy=False)


def encode(frame,kind):
    options = dict(compression='zstd',compression_level=5,index=False,engine='pyarrow')
    if kind=='vector':
        options.update(use_dictionary=['position'],column_encoding={'row':'DELTA_BINARY_PACKED'})
    return frame.to_parquet(**options)


def payload(mod,spec):
    name,kind,n,fields = spec
    frame = data(mod,spec)
    schema = [[field.name,str(field.type),field.nullable] for field in
              pa.Schema.from_pandas(frame,preserve_index=False)]
    require(len(frame)==n and schema==fields,'schema '+name+'/'+kind+' '+str(
            [(x,y) for x,y in zip(fields,schema) if x!=y])[:160])
    blob = encode(frame,kind)
    require(pq.ParquetFile(pa.BufferReader(blob)).metadata.num_rows==n,'rows')
    return blob


def measure(mod,role):
    unit = os.statvfs(TEMP).f_frsize
    tables = []
    for spec in specs(role):
        blob = payload(mod,spec)
        name,kind,n,_ = spec
        full = (len(blob)+unit-1)//unit*unit+META
        tables.append(dict(name=name,kind=kind,rows=n,sha=sha(blob),charge=full,size=len(blob)))
        del blob
    cost = sum(x['charge'] for x in tables)+SERVICE+SAFETY
    return dict(items=tables,charge=cost,limit=GIB,ok=cost<=GIB)


def run(num):
    require(re.fullmatch('[0-9]{2}',num),'version')
    log = HERE/('estimate'+num+'.jsonl')
    require(TEMP.resolve()==TEMP and shutil.disk_usage(TEMP).free>3*GIB,'space preflight')
    emit(log,'START',code=sha(Path(__file__).read_bytes()),probe=PROBE,generator=SCRIPT,
         service=SERVICE,safety=SAFETY,free=shutil.disk_usage(TEMP).free)
    try:
        mod = generator()
        projected = []
        for role in ROLES:
            t = time.monotonic()
            result = measure(mod,role)
            projected.append(result['charge'])
            emit(log,'MEASURED',role=role,seconds=time.monotonic()-t,**result)
            print(role,result['charge'],flush=True)
        status = 'FITS' if max(projected)<=GIB else 'OVER_LIMIT'
        emit(log,status,charges=projected)
        print(status,sha(log.read_bytes()))
    except BaseException as exc:
        emit(log,'ERROR',reason=repr(exc))
        raise


if __name__=='__main__':
    run(sys.argv[1])
