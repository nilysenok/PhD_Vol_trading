"""Independent compact-v1 decoder. Paths come only from the caller and fixed anchor contract."""
from pathlib import Path
import hashlib
import json
import re

import pandas as pd
import pyarrow.parquet as pq

DATA=Path(__file__).resolve().parents[4]/'data/regen/gl3v_gibrid'
KEEP=('ticker','date','tp','rv','state','H152_P22','f_harj','B')
FIELDS={'version','name','period','h','columns','anchor_sha256','parquet_sha256','inherited'}
PATTERN=re.compile(r'^(H([1-9][0-9]*)_P(?:5|22|63))_(full|T2019|extended)_h(1|5|22)\.parquet$')
CUT=pd.Timestamp('2026-02-03')


class CompactError(ValueError):
    pass


def require(condition,message):
    if not condition:raise CompactError(message)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def unique_object(items):
    result={}
    for key,value in items:
        require(key not in result,f'Duplicate manifest key: {key}')
        result[key]=value
    return result


def names(value,label):
    require(type(value) is list and all(type(x) is str and x for x in value),f'Invalid {label}')
    require(len(value)==len(set(value)),f'Duplicate {label}')
    return value


def bounded_frame(path):
    # Do not materialize observations beyond the already authorized boundary.
    metadata=pq.ParquetFile(path).metadata
    p=pd.read_parquet(path,filters=[('date','<=',CUT),('tp','<=',CUT)])
    require(len(p)==metadata.num_rows,f'Rows beyond authorized boundary: {path.name}')
    require(not p.empty,'Empty compact or anchor')
    require(pd.api.types.is_datetime64_any_dtype(p.date.dtype) and pd.api.types.is_datetime64_any_dtype(p.tp.dtype),'Invalid date dtype')
    require(p[['date','tp']].notna().all().all() and p.tp.gt(p.date).all(),'Invalid date keys')
    require(not p.duplicated(['ticker','date']).any() and not p.duplicated(['ticker','tp']).any(),'Duplicate row keys')
    return p


def read(path,columns=None):
    path=Path(path)
    match=PATTERN.fullmatch(path.name)
    require(match is not None,'Invalid compact filename')
    name,round_text,period,h_text=match.groups();n=int(round_text);h=int(h_text)
    require(n>=519,'Compact format is restricted to n>=519')
    expected=DATA/f'krug_{n}'/path.name
    require(path.resolve()==expected.resolve(),'Noncanonical compact path')
    manifest_path=path.with_suffix('.json')
    try:
        manifest=json.loads(manifest_path.read_text(),object_pairs_hook=unique_object)
    except (OSError,json.JSONDecodeError) as error:raise CompactError('Missing or invalid compact manifest') from error
    require(type(manifest) is dict and set(manifest)==FIELDS,'Unexpected manifest fields; routes are forbidden')
    require(type(manifest['version']) is int and manifest['version']==1,'Unsupported compact version')
    require(manifest['name']==name and manifest['period']==period,'Manifest name/period mismatch')
    require(type(manifest['h']) is int and manifest['h']==h,'Manifest horizon mismatch')
    order=names(manifest['columns'],'columns');inherited=names(manifest['inherited'],'inherited')
    require(set(KEEP).issubset(order) and name in order,'Mandatory fields missing from full columns')
    for key in ('anchor_sha256','parquet_sha256'):
        require(type(manifest[key]) is str and re.fullmatch('[0-9a-f]{64}',manifest[key]) is not None,f'Invalid {key}')
    # No path or filename from the manifest participates in anchor resolution.
    anchor_path=DATA/'krug_152'/f'H152_P22_{period}_h{h}.parquet'
    require(sha256(anchor_path)==manifest['anchor_sha256'],'Anchor SHA mismatch')
    require(sha256(path)==manifest['parquet_sha256'],'Parquet SHA mismatch')
    anchor=bounded_frame(anchor_path);payload=bounded_frame(path)
    require(all(c in anchor for c in KEEP if c!='B'),'Anchor mandatory fields missing')
    require(inherited==[c for c in anchor.columns if c not in KEEP],'Inherited fields/order mismatch')
    require(list(payload.columns)==[c for c in order if c not in inherited],'Payload fields/order mismatch')
    require(set(order)==set(anchor.columns)|set(payload.columns),'Full schema mismatch')
    require(set(KEEP).issubset(payload.columns) and name in payload,'Compact mandatory fields missing')
    require(len(anchor)==len(payload),'Anchor/compact row count mismatch')
    require(not set(inherited)&set(payload.columns),'Inherited field stored in compact payload')
    common=[c for c in payload.columns if c in anchor and c!='B']
    try:
        pd.testing.assert_frame_equal(payload[common],anchor[common],check_exact=True,check_dtype=True,check_like=False)
    except AssertionError as error:raise CompactError('Anchor overlap/keys/row order mismatch') from error
    allowed_year=payload.date.dt.year.between(2017,2025) if period=='full' else payload.date.dt.year.eq(2019) if period=='T2019' else payload.date.between('2017-01-01',CUT)
    require(allowed_year.all(),'Period date mismatch')
    result=anchor.copy(deep=True)
    for c in payload:result[c]=payload[c].copy(deep=True)
    result=result.loc[:,order]
    if columns is not None:
        requested=names(list(columns),'requested columns')
        require(set(requested).issubset(result.columns),'Unknown requested column')
        result=result.loc[:,requested]
    return result
