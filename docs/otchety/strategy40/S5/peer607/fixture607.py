"""One authorized peer review of the signed artificial matrix. No market imports."""
from datetime import datetime, timezone
import json
import os
import shutil
import signal
import sys
import traceback
from . import assessment607 as review,fixture507_read as reader

MAX=128*1024
RESERVE=(9*1024+256)*2**20
ROOT=reader.ROOT


def packed(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()


def method():
    sources=[*sorted(ROOT.glob('*.py')),ROOT/'FIXTURE.md']
    return dict(code={f.name:reader.digest(f.read_bytes()) for f in sources},documents=reader.PINS,
                reserve=RESERVE,cap=MAX,rows=66366,files=51,mode='matrix_01')


def emit(f,event,**kwargs):
    line=packed(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**kwargs))
    assert f.tell()+len(line)<=MAX-(4096 if event not in ('ERROR','INTERRUPTED') else 0)
    assert f.write(line)==len(line)
    f.flush()
    os.fsync(f.fileno())


def run(version,sha):
    if not __debug__ or version!='01' or ROOT!=ROOT.resolve():
        raise ValueError('scope')
    code=method()
    if sha!=reader.digest(packed(code)):
        raise ValueError('method')
    receipt=ROOT/'matrix01.jsonl'
    with receipt.open('xb') as f:
        emit(f,'START',method=sha,code=code,num=version)
        try:
            assert shutil.disk_usage(ROOT).free>RESERVE+MAX
            data,meta=reader.load()
            assert len(data)==51 and sum(map(len,data.values()))==66366
            emit(f,'VERIFIED',files=meta)
            result=review.assess(data)
            assert method()==code
            emit(f,'SUCCESS',result=result)
        except BaseException as e:
            emit(f,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',
                 reason=repr(e)[:250],trace=traceback.format_exc()[-800:])
            raise
    print(reader.digest(receipt.read_bytes()),receipt.stat().st_size)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
