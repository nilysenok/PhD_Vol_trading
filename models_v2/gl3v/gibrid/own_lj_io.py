"""Deterministic own-LJ forecast/state serialization; no source or oracle reader."""
from hashlib import sha256
from io import BytesIO
import json
import zipfile
import numpy as np


def packet(arrays):
    stream=BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,value in sorted(arrays.items()):
            value=np.asarray(value)
            if value.ndim:value=np.ascontiguousarray(value)
            if value.dtype.hasobject:raise ValueError('object serialization')
            if value.dtype.kind in 'fiuc':value=value.astype(value.dtype.newbyteorder('<'),copy=False)
            one=BytesIO();np.lib.format.write_array(one,value,allow_pickle=False)
            info=zipfile.ZipInfo(name+'.npy',date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,one.getvalue(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    return stream.getvalue()


def store(path,arrays,check):
    raw=packet(arrays)
    if check:
        if path.read_bytes()!=raw:raise ValueError('replay differs '+path.name)
    else:
        with path.open('xb') as stream:stream.write(raw)
    forecasts={name:dict(shape=list(arrays[name].shape),
                         sha256=sha256(np.ascontiguousarray(arrays[name],dtype='<f8').tobytes()).hexdigest())
               for name in ('B','XP','T0','L_J')}
    return dict(file=path.name,sha256=sha256(raw).hexdigest(),forecasts=forecasts)


def manifest(path,value,check):
    raw=(json.dumps(value,indent=2,sort_keys=True)+'\n').encode()
    if check:
        if path.read_bytes()!=raw:raise ValueError('manifest differs')
    else:
        with path.open('xb') as stream:stream.write(raw)
