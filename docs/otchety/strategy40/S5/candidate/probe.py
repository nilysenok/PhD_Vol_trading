"""Publish compact schema fingerprints from a verified artificial wave only."""
import os
from pathlib import Path
import pyarrow as pa
import json
import re
import sys

from candidate.pack import BASE,NAMES,check_rebuild,limit,shape
from candidate.diagnostic import PIN,HERE,checksum
from candidate.wave import restore,TEMP,ROLES,receipt
from control05_scores import emit
from r05_adapter import bind,require


def run(num):
    require(re.fullmatch('[0-9]{2}',num),'version')
    bind()
    log = HERE/('probe'+num+'.jsonl')
    root = TEMP/'integrated05_02'
    inputs = {k:checksum(HERE/k) for k in ('pack.py','test_pack.py','probe.py','PACK.md')}
    emit(log,'START',code=inputs,pin=PIN)
    try:
        require(root.resolve()==root and checksum(root/'wave.jsonl')==PIN
                and checksum(HERE/'integrated02.jsonl')==PIN,'not synthetic')
        start,end = map(json.loads,(root/'wave.jsonl').read_text().splitlines())
        require(start['mode']=='SYNTHETIC' and end['status']=='SUCCESS'
                and end['saved']==receipt(root),'unverified publication')
        for role in ROLES:
            stream = restore(root,role)
            next(stream)
            checks,schemas = {},{}
            for name in NAMES:
                tables,_ = next(stream)
                if name==BASE:
                    original = tables['positions']
                else:
                    checks[name] = check_rebuild(original,tables['positions'],role,name)
                for key,frame in tables.items():
                    require(len(frame)<=limit(name,key),'rows '+key)
                    fields = [[f.name,str(f.type),f.nullable] for f in
                              pa.Schema.from_pandas(frame,preserve_index=False)]
                    schemas[name+'/'+key] = dict(rows=len(frame),fields=fields)
            emit(log,'VERIFIED',role=role,checks=checks,schemas=schemas)
        require(receipt(root)==end['saved'] and all(checksum(HERE/k)==v for k,v in inputs.items()),
                'changed during review')
    except BaseException as exc:
        emit(log,'ERROR',reason=repr(exc))
        raise
    emit(log,'SUCCESS')
    print(checksum(log))


if __name__=='__main__':
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP/'numba')
    run(sys.argv[1])
