"""One comparison of the saved CHECK02 binding with current(), before verify."""
import hashlib
import json
import os
import sys
import re
from pathlib import Path
from datetime import datetime, timezone

DIR=Path(__file__).resolve().parent
PROOF=DIR.parent/'s507'/'check02.jsonl'
ACT='71d9f262c5fe4b30a5fce12162659895d2c6b26acf6df5dca439b8cb14ebe17f'
CHECK='e8ddbfb9ce531502ec62de348f98395a052741fa8e903e7f5f1717e20d43996c'
GRANT='07eb13c2d5c8cb5ac1a23682050260de76cbcad592cbe19c14da187bf35644f6'
LOG=DIR/'diff01.jsonl'
LIMIT=65536
NA=object()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def describe(value,pack):
    if value is NA:
        return None
    if isinstance(value,str) and re.fullmatch('[a-f0-9]{64}',value):
        return value
    return sha(pack(value))


def differences(old,new,pack,trail=()):
    if isinstance(old,dict) and isinstance(new,dict):
        for k in sorted(old.keys() | new.keys()):
            yield from differences(old.get(k,NA),new.get(k,NA),pack,trail+(k,))
    elif old is NA or new is NA or pack(old)!=pack(new):
        yield dict(path=list(trail),saved=describe(old,pack),current=describe(new,pack))


def compare(raw,snapshot,pack,expected):
    if sha(raw)!=expected:
        raise ValueError('CHECK02 signature')
    rows=[json.loads(line) for line in raw.splitlines()]
    if rows[1]['status']!='BOUND' or rows[-1]['status']!='PASS':
        raise ValueError('CHECK02 incomplete')
    saved=rows[1]['sources']
    orig=sha(pack(saved))
    if orig!=rows[-1]['source_sha']:
        raise ValueError('saved sources')
    current=snapshot()
    live=sha(pack(current))
    diff=list(differences(saved,current,pack))
    if (not diff)!=(orig==live and saved==current):
        raise ValueError('inconsistent comparison')
    return dict(bound=orig,now=live,differences=diff)


def emit(f,status,**data):
    row=dict(status=status,utc=datetime.now(timezone.utc).isoformat(),calls=0,**data)
    b=(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n').encode()
    if f.tell()+len(b)>LIMIT:
        raise ValueError('journal limit')
    if f.write(b)!=len(b):
        raise OSError('write failed')
    f.flush()
    os.fsync(f.fileno())


def main():
    if len(sys.argv)!=2 or sys.argv[1]!='01':
        raise ValueError('version')
    with LOG.open('xb') as f:
        emit(f,'START',code=sha(Path(__file__).read_bytes()),incident=ACT,grant=GRANT,proof=CHECK)
        try:
            if sha((DIR/'STOP01.md').read_bytes())!=ACT or PROOF.is_symlink():
                raise ValueError('binding')
            from s507.check import current,packed
            result=compare(PROOF.read_bytes(),current,packed,CHECK)
            emit(f,'DIFF' if result['differences'] else 'SAME',**result)
            print(result)
        except BaseException as error:
            emit(f,'ERROR',reason=type(error).__name__)
            raise


if __name__=='__main__':
    main()
