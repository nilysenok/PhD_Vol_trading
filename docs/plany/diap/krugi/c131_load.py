"""Engineering fixture, only the saved generated schema, no financial calculations."""
from pathlib import Path
import json
import os
import resource
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from c131_storage import BLOCK, digest, patch_bytes, checked_bytes, ensure

HERE = Path(__file__).resolve().parent
STATE = HERE.parent/'state'
PROOF = STATE/'c131_synthetic_positive_01.jsonl'


def expand(schema, original, seed):
    dates = pd.bdate_range('2014-01-01','2021-12-31').values
    bars = 54*len(dates)
    idx = np.arange(17*bars)
    minute = (600+idx%54*10).astype('int32')
    day = dates[idx%bars//54]
    stamp = day+minute.astype('timedelta64[m]')
    values = dict(bar=idx%bars,i_setki=idx%bars,i_dnya=idx%bars//54,
                  ticker=np.array(['S'+str(i) for i in range(17)],object)[idx//bars],
                  vremya=stamp,den=day,minute=minute,decision_time=stamp+np.timedelta64(10,'m'),
                  zapret_div=idx%301==0)
    for name in schema.names:
        if name in values:
            continue
        rng = np.random.default_rng(int(digest(name.encode())[:8],16))
        if name=='position':
            values[name] = np.random.default_rng(seed).integers(2,size=len(idx)).astype(float)
        elif schema.field(name).type==pa.int8():
            values[name] = rng.integers(-1,2,size=len(idx),dtype=np.int8)
        else:
            values[name] = rng.random(len(idx))+dict(high=3,low=1).get(name,2)
            if original:
                values[name][-bars:] *= 10
    df = pd.DataFrame({k:values[k] for k in schema.names},copy=False)
    ensure(pa.Schema.from_pandas(df,preserve_index=False).equals(schema),'Schema drift')
    return df


def measure(root,event,emit):
    prior = {}
    origin = {}
    totals = [0,0]
    files = event['files']
    ensure(all(digest(checked_bytes(root/k))==v for k,v in files.items()),'Fixture drift')
    paths = [k for k in files if k.endswith('/positions.parquet')]
    order = ['original_unmasked_standard','original_cut_standard','normalized_cut_standard',
             'normalized_cut_fullraw','primary']
    ids = ['C131:'+x+'-S6' for x in 'CTRL REF118 BASE LEFT RIGHT OLD DAY T'.split()]
    def sequence(k):
        code = bytes.fromhex(Path(k).parents[1].name.split('_')[1]).decode()
        return ids.index(code),order.index(Path(k).parent.name)
    seeds = {k:13100+i for i,k in enumerate(sorted(paths,key=lambda k:sequence(k)[1]))}
    paths.sort(key=sequence)
    ensure(len(paths)==11,'Count')
    block = os.statvfs(root).f_frsize
    for i,k in enumerate(paths):
        schema = pq.read_schema(root/k)
        frame = expand(schema,i<2,seeds[k])
        raw = frame.to_parquet(index=False,engine='pyarrow',compression='zstd',
                               compression_level=5,row_group_size=len(frame))
        prefix = digest(raw[:BLOCK])
        key = (prefix,tuple(frame.columns),tuple(map(str,frame.dtypes)))
        full = ((len(raw)+block-1)//block)*block
        diff = min(full,patch_bytes(prior[key],raw)) if key in prior else full
        prior.setdefault(key,raw)
        totals[0] += full
        totals[1] += diff
        emit(dict(role=root.name,path=k,rows=len(frame),logical=len(raw),rounded=full,
                  schema_sha=digest(json.dumps(key[1:]).encode()),prior=origin.get(key),
                  blocks=patch_bytes(prior[key],raw)//BLOCK if key in origin else None,
                  clone_estimate=diff,sha=digest(raw),prefix=prefix))
        origin.setdefault(key,k)
        del raw, frame
    return totals


def run(output):
    with output.open('xb',buffering=0) as f:
        def emit(obj):
            line = (json.dumps(obj,sort_keys=True)+'\n').encode()
            ensure(f.write(line)==len(line),'Log write')
            os.fsync(f.fileno())
        start = time.monotonic()
        emit(dict(status='START',source=digest(checked_bytes(Path(__file__))),
                  proof=digest(checked_bytes(PROOF)),pandas=pd.__version__,numpy=np.__version__,
                  arrow=pa.__version__,block=BLOCK))
        try:
            rows = list(map(json.loads,PROOF.read_bytes().splitlines()))
            ensure(rows[-1]['status']=='SUCCESS' and rows[0]['kind']=='positive','Proof')
            p = Path(rows[2]['synthetic_root']).resolve(strict=True)
            result = {}
            for name,event in zip(('author','independent'),rows[3:5]):
                ensure(name==event['role'],'Role')
                result[name] = measure(p/name,event,emit)
            emit(dict(status='SUCCESS',bytes=result,elapsed=time.monotonic()-start,
                      peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        except BaseException as e:
            emit(dict(status='ERROR',error=repr(e),elapsed=time.monotonic()-start))
            raise
