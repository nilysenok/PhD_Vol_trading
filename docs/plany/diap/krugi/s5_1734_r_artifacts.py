"""Durable R-only evidence. Import boundary is stdlib-only."""
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import traceback
import uuid

HEADER = ['n','opisanie_ili_pravilo','R_sharpe_ew','R1_sharpe_ew','R2_sharpe_ew',
    'R_dohodnost_pct','R_prosadka_pct','R_dolya_pribylnyh_dnej_pct']


class EquivalenceError(ValueError):
    pass


def serial(value):
    return value.item() if hasattr(value,'item') else str(value)


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),default=serial).encode()


def sha_json(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(1<<20),b''):
            h.update(data)
    return h.hexdigest()


def digest(value):
    """Only emitted selected tables, never raw source-file bytes."""
    if isinstance(value,(bytes,bytearray,memoryview)):
        return hashlib.sha256(bytes(value)).hexdigest()
    import numpy as np
    import pandas as pd
    if isinstance(value,(pd.DataFrame,pd.Series,pd.Index)):
        schema = dict(type=type(value).__name__,shape=value.shape,
            dtype=str(getattr(value,'dtype','')),name=str(getattr(value,'name','')))
        if isinstance(value,pd.DataFrame):
            schema.update(columns=list(value.columns),dtypes=[str(x) for x in value.dtypes])
        if hasattr(value,'index'):
            schema.update(index_dtype=str(value.index.dtype),index_names=list(value.index.names))
        h = hashlib.sha256(canonical(schema))
        h.update(pd.util.hash_pandas_object(value,index=True).to_numpy(dtype='<u8').tobytes())
        return h.hexdigest()
    if isinstance(value,np.ndarray):
        return hashlib.sha256(canonical([value.shape,value.dtype.str])+np.ascontiguousarray(value).tobytes()).hexdigest()
    if isinstance(value,dict):
        return sha_json({str(k):digest(v) for k,v in sorted(value.items())})
    return sha_json(value)


def durable_json(path,value,append=False):
    mode = 'ab' if append else 'xb'
    with Path(path).open(mode) as stream:
        stream.write(canonical(value)+b'\n')
        stream.flush()
        os.fsync(stream.fileno())


def record_start(ledger,name,attempt_id,run_id,role='author'):
    path = Path(ledger)
    rows = []
    new = not path.exists() or path.stat().st_size==0
    if not new:
        with path.open(newline='') as stream:
            reader = csv.reader(stream)
            if next(reader)!=HEADER:
                raise ValueError('Unexpected attempt CSV schema')
            rows = list(reader)
    desc = f'S5/1734 R_ONLY {name}; diagnostic fixed replay; no new hypotheses'
    desc += f'; role={role}; START; attempt_id={attempt_id}; run_id={run_id}'
    with path.open('a',newline='') as stream:
        writer = csv.writer(stream)
        if new:
            writer.writerow(HEADER)
        writer.writerow([len(rows)+1,desc,*['']*6])
        stream.flush()
        os.fsync(stream.fileno())


def save_payload(folder,result):
    """Save nested frames/arrays once; JSON skeleton references immutable files."""
    import numpy as np
    import pandas as pd
    def save(value,stem):
        if isinstance(value,pd.DataFrame):
            path = folder/f'{stem}.parquet'
            value.to_parquet(path,index=False)
            return dict(artifact=path.name,type='dataframe')
        if isinstance(value,np.ndarray):
            path = folder/f'{stem}.npy'
            with path.open('xb') as stream:
                np.save(stream,value,allow_pickle=False)
            return dict(artifact=path.name,type='array')
        if isinstance(value,dict):
            return {str(k):save(v,stem+'_'+str(i)) for i,(k,v) in enumerate(value.items())}
        if isinstance(value,(list,tuple)):
            return [save(v,stem+'_'+str(i)) for i,v in enumerate(value)]
        return value
    skeleton = save(result,'payload')
    durable_json(folder/'payload.json',skeleton)
    artifacts = {}
    for path in sorted(folder.iterdir()):
        if path.is_file():
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
            artifacts[path.name] = sha_file(path)
    return artifacts


def case_manifest(folder,record,filename):
    files = sorted(p for p in folder.iterdir() if p.name!=filename)
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError('Unapproved case-output member')
    artifacts = {p.name:sha_file(p) for p in files}
    durable_json(folder/filename,dict(artifacts=artifacts,event=record['event'],
        attempt_id=record['attempt_id'],name=record['name'],run_id=record['run_id']))


def evaluate(name,callback,metric_fn,out,ledger,run_id,baseline_check=None,role='author'):
    """Exactly one terminal event; equivalence is part of evaluation, not after."""
    if name not in ('base',*[f'{i:02d}' for i in range(1,22)]):
        raise ValueError('Unplanned fixed descriptor ID')
    folder = Path(out)/name
    folder.mkdir(exist_ok=False)
    attempt = uuid.uuid4().hex
    start = dict(event='START',name=name,attempt_id=attempt,run_id=run_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat())
    record_start(ledger,name,attempt,run_id,role)
    durable_json(Path(out)/'outcomes.jsonl',start,append=True)
    terminal = dict(start)
    try:
        result = callback()
        save_payload(folder,result)
        values = metric_fn(result)
        terminal['metrics'] = values
        if baseline_check is not None:
            baseline_check(values)
        durable_json(folder/'metrics.json',values)
        terminal.update(event='SUCCESS',metrics=values,manifest=f'{name}/manifest.json')
        case_manifest(folder,terminal,'manifest.json')
    except BaseException as error:
        status = 'INTERRUPTED' if isinstance(error,(KeyboardInterrupt,SystemExit)) else 'ERROR'
        terminal.update(event=status,error=repr(error),subtype='EQUIVALENCE'
            if isinstance(error,EquivalenceError) else type(error).__name__,
            traceback=traceback.format_exc(),manifest=f'{name}/failure_manifest.json')
        durable_json(folder/'failure.json',terminal)
        case_manifest(folder,terminal,'failure_manifest.json')
    # Outside the try: failed terminal I/O cannot manufacture a second outcome.
    durable_json(Path(out)/'outcomes.jsonl',terminal,append=True)
    return terminal


def verify_event_bindings(result,rows):
    starts = [r for r in rows if r['event']=='START']
    terminal = [r for r in rows if r['event']!='START']
    ids = ('base',*[f'{i:02d}' for i in range(1,22)])
    names = [r['name'] for r in starts]
    if names!=list(ids[:len(starts)]) or result['not_run']!=list(ids[len(starts):]):
        raise ValueError('Actual calls/NOT_RUN must partition the ordered fixed22')
    if set(result['records'])!=set(names) or result['actual_calls']!=len(starts):
        raise ValueError('Saved records do not match actual calls')
    start_ids = [r['attempt_id'] for r in starts]
    terminal_ids = [r['attempt_id'] for r in terminal]
    if len(set(start_ids))!=len(starts) or len(set(terminal_ids))!=len(terminal) or set(start_ids)!=set(terminal_ids):
        raise ValueError('Exactly one START and terminal per unique attempt required')
    by_id = {r['attempt_id']:r for r in terminal}
    for start in starts:
        last = by_id[start['attempt_id']]
        record = result['records'][start['name']]
        keys = ('name','attempt_id','run_id')
        if any(start[k]!=last[k] or record[k]!=last[k] for k in keys):
            raise ValueError('Attempt identity/name/run binding changed')
        if start['run_id']!=result['run_id'] or sha_json(last)!=sha_json(record):
            raise ValueError('Result/terminal record binding changed')
        if last['event'] not in ('SUCCESS','ERROR','INTERRUPTED'):
            raise ValueError('Unknown terminal outcome')


def verify_case(folder,record):
    filename = 'manifest.json' if record['event']=='SUCCESS' else 'failure_manifest.json'
    path = folder/filename
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Terminal manifest missing:{record["name"]}')
    manifest = json.loads(path.read_text())
    if any(manifest.get(k)!=record[k] for k in ('name','attempt_id','run_id','event')):
        raise ValueError('Manifest identity differs from terminal record')
    members = [p for p in folder.iterdir() if p.name!=filename]
    if any(p.is_symlink() or not p.is_file() for p in members):
        raise ValueError('Unapproved case-output member')
    if set(manifest['artifacts'])!={p.name for p in members}:
        raise ValueError('Exact case artifact inventory differs from manifest')
    required = {'payload.json','metrics.json'} if record['event']=='SUCCESS' else {'failure.json'}
    if not required<=set(manifest['artifacts']):
        raise ValueError('Required result artifacts omitted')
    reference = json.loads((folder/('metrics.json' if record['event']=='SUCCESS' else 'failure.json')).read_text())
    expected = record['metrics'] if record['event']=='SUCCESS' else record
    if sha_json(reference)!=sha_json(expected):
        raise ValueError('Metric/failure payload differs from terminal record')
    for relative,expected_sha in manifest['artifacts'].items():
        if Path(relative).name!=relative or sha_file(folder/relative)!=expected_sha:
            raise ValueError(f'Artifact changed:{folder/relative}')


def verify_artifacts(out):
    out = Path(out)
    result = json.loads((out/'result.json').read_text())
    if not {'records','run_id','actual_calls','not_run'}<=set(result):
        raise ValueError('Incomplete saved result schema')
    rows = [json.loads(s) for s in (out/'outcomes.jsonl').read_text().splitlines()]
    verify_event_bindings(result,rows)
    for name,record in result['records'].items():
        verify_case(out/name,record)
    starts = [r for r in rows if r['event']=='START']
    return dict(status='ARTIFACT PASS',actual_calls=len(starts),historical_computation=False)
