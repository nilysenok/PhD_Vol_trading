"""Deterministic compressed diagnostic arrays plus JSON metadata, never pickle."""
import json
import math
from hashlib import sha256
import numpy as np
from models_v2.gl3v.gibrid.own_lj_io import packet


def canonical(value):
    return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def encode(value):
    arrays={}
    def walk(v):
        if isinstance(v,np.ndarray):
            name='a'+str(len(arrays)).zfill(6);arrays[name]=v
            return {'__array__':name}
        if isinstance(v,np.datetime64):return str(v)
        if isinstance(v,np.generic):return walk(v.item())
        if isinstance(v,dict):
            if set(v)=={'__array__'}:raise ValueError('841_DEEP_RESERVED_CODEC_KEY')
            return {str(k):walk(v[k]) for k in sorted(v,key=str)}
        if isinstance(v,(list,tuple)):return [walk(x) for x in v]
        if isinstance(v,float) and not math.isfinite(v):raise ValueError('841_DEEP_NONFINITE_METADATA')
        return v
    arrays['metadata_json']=np.array(canonical(walk(value)).decode())
    return packet(arrays)


def decode(path):
    with np.load(path,allow_pickle=False) as data:
        tree=json.loads(str(data['metadata_json']))
        def walk(v):
            if isinstance(v,dict):
                if set(v)=={'__array__'}:return data[v['__array__']].copy()
                return {k:walk(x) for k,x in v.items()}
            if isinstance(v,list):return [walk(x) for x in v]
            return v
        return walk(tree)


def store(path,value,check,array_packet=True):
    raw=encode(value) if array_packet else canonical(value)
    if check:
        if path.read_bytes()!=raw:raise ValueError('841_DEEP_READONLY_REPLAY_DIFFERS:'+path.name)
    else:
        with path.open('xb') as stream:stream.write(raw)
    return sha256(raw).hexdigest()


def compact(block):
    result=dict(block)
    result['rich_projection']={k:v for k,v in block['rich_projection'].items() if k!='training_residual'}
    result['contrasts']={name:{k:v for k,v in record.items() if k not in
        ('target_event_records','source_update_records')} for name,record in block['contrasts'].items()}
    return result
