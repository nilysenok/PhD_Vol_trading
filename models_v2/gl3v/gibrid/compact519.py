"""Lossless round storage. Resolve the common anchor locally, never from metadata."""
from hashlib import sha256
from io import BytesIO
import json
import re
import pandas as pd

KEEP = ('ticker','date','tp','rv','state','H152_P22','f_harj','B')


def paths(path):
    match = re.fullmatch(r'(H([1-9][0-9]*)_P(?:5|22|63))_(full|extended|T2019)_h(1|5|22)\.parquet',path.name)
    if not match:
        raise ValueError(path)
    name,n,period,h = match.groups()
    if int(n)<519 or path.parent.name!=f'krug_{n}':
        raise ValueError(path)
    anchor = path.parent.parent/'krug_152'/f'H152_P22_{period}_h{h}.parquet'
    return anchor,dict(version=1,name=name,period=period,h=int(h))


def unique(entries):
    obj = dict(entries)
    if len(obj) != len(entries):
        raise ValueError('duplicate manifest keys')
    return obj


def unpack(path):
    data = path.read_bytes()
    return pd.read_parquet(BytesIO(data)),sha256(data).hexdigest()


def validate(frame,ref):
    if not frame.columns.is_unique or not ref.columns.is_unique or not set(KEEP)<=set(frame):
        raise ValueError('column contract')
    if not set(KEEP[:-1])<=set(ref) or 'B' in ref or ref.duplicated(['ticker','date']).any():
        raise ValueError('anchor')
    pd.testing.assert_frame_equal(frame[ref.columns],ref,check_exact=True)
    for c in ref.select_dtypes(include='number'):
        if frame[c].to_numpy().tobytes()!=ref[c].to_numpy().tobytes():
            raise ValueError(f'bit mismatch {c}')


def write(path,frame):
    anchor,meta = paths(path)
    if int(meta['name'][1:].split('_')[0])>=588:
        raise ValueError('Use compact588.write_group for complete rounds')
    ref,digest = unpack(anchor)
    validate(frame,ref)
    if meta['name'] not in frame or path.with_suffix('.json').exists():
        raise ValueError(path)
    inherited = [c for c in ref if c not in KEEP]
    with path.open('xb') as f:
        frame.drop(columns=inherited).to_parquet(f,index=False,compression='zstd')
    meta.update(columns=list(frame),inherited=inherited,anchor_sha256=digest,
                parquet_sha256=sha256(path.read_bytes()).hexdigest())
    with path.with_suffix('.json').open('x') as out:
        json.dump(meta,out,sort_keys=True,indent=2)
    pd.testing.assert_frame_equal(read(path),frame,check_exact=True)


def read(path):
    anchor,identity = paths(path)
    if int(identity['name'][1:].split('_')[0])>=588:
        from .compact588 import read_registered
        return read_registered(path)
    meta = json.loads(path.with_suffix('.json').read_text(),object_pairs_hook=unique)
    if type(meta['version']) is not int or type(meta['h']) is not int:
        raise ValueError('manifest integer fields')
    ref,digest = unpack(anchor)
    delta,checksum = unpack(path)
    columns = meta['columns']
    inherited = [c for c in ref if c not in KEEP]
    expected = dict(**identity,anchor_sha256=digest,parquet_sha256=checksum,
                    columns=columns,inherited=inherited)
    if meta!=expected or identity['name'] not in delta or len(columns)!=len(set(columns)):
        raise ValueError('manifest mismatch')
    if list(delta)!=[c for c in columns if c not in inherited] or not set(inherited)<=set(columns):
        raise ValueError('projection mismatch')
    full = pd.concat([delta,ref[inherited]],axis=1)[columns]
    validate(full,ref)
    return full
