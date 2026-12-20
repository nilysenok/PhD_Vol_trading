"""One artificial peer review. No command-line paths or modes. Never re-open a completed attempt."""
from datetime import datetime,timezone
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import zlib
from model_s507 import HEAD,UNITS,check,verified_text,COLUMNS
from codec_s507 import sha,manifest,restore,packed,FORMAT,FIXTURES,MATRIX
from audit_s507 import verify

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[4]
SRC=HERE.parents[1]/"S5"
TEMP=PROJECT/"data/run/strategy40/S5"
MATRIX_NAME="published507_matrix_01"
RECEIPT=HERE/"matrix01.jsonl"
TEXTS={"headers07/headers01.jsonl":HEAD,"report07/UNITS.md":UNITS,
       "report07/FORMAT.md":FORMAT,"report07/FIXTURES.md":FIXTURES}
CODE=("SCHEME.md","MATRIX.md","model_s507.py","exact_s507.py","money_s507.py","audit_s507.py",
      "codec_s507.py","matrix_s507.py","test_model_s507.py","test_exact_s507.py","test_money_s507.py",
      "test_audit_s507.py","test_codec_s507.py","test_entry_s507.py")
LIMIT=128*1024
RESERVE=9*1024**3+256*1024**2


def checked(p,limit,target=None):
    check(p.resolve(strict=True)==p and p.is_file() and 0<p.stat().st_size<=limit,"file scope "+p.name)
    with p.open("rb") as f:
        blob=f.read(limit+1)
    check(len(blob)<=limit and len(blob)==p.stat().st_size,"file size "+p.name)
    if target is not None:
        check(sha(blob)==target,"SHA "+p.name)
    return blob


def sources():
    return {f:sha(checked(HERE/f,2**20)) for f in CODE}


def log(f,event,**items):
    data=packed(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),calls=0,**items))
    check(f.tell()+len(data)<=LIMIT,"log size")
    check(f.write(data)==len(data),"short journal")
    f.flush()
    os.fsync(f.fileno())


def fetch(emit,source,temporary):
    texts={k:checked(source/k,2**20,h) for k,h in TEXTS.items()}
    keys=verified_text(texts["headers07/headers01.jsonl"],texts["report07/UNITS.md"])["matrix"]
    report=checked(temporary/(MATRIX_NAME+".jsonl"),2**20,MATRIX)
    refs=manifest(report)
    blobs={}
    for k in sorted(COLUMNS):
        spec=refs[k]
        blob=checked(temporary/MATRIX_NAME/(k+".jsonl.gz"),spec["bytes"],spec["sha"])
        check(len(blob)==spec["bytes"],"gzip size "+k)
        blobs[k]=blob
    emit("SEALED",files=refs,packed_bytes=sum(map(len,blobs.values())))
    data={}
    for k in sorted(COLUMNS):
        try:
            data[k]=restore(blobs[k],refs[k],keys[k])
        except Exception as exc:
            raise ValueError("decode "+k) from exc
    emit("DECODED",rows={k:len(data[k]) for k in sorted(COLUMNS)},
         plain_bytes=sum(t["plain_bytes"] for t in refs.values()))
    return data


def run():
    check(sys.version_info[:3]==(3,9,6) and zlib.ZLIB_VERSION==zlib.ZLIB_RUNTIME_VERSION=="1.2.12","versions")
    check(shutil.disk_usage(HERE).free>RESERVE+LIMIT,"space before START")
    code=sources()
    with RECEIPT.open("xb") as f:
        def emit(event,**items):
            log(f,event,**items)
        start=time.monotonic()
        emit("START",trial="01",mode="matrix",code=code,texts=TEXTS,manifest=MATRIX,
             limit=LIMIT,reserve=RESERVE)
        try:
            result=verify(fetch(emit,SRC,TEMP))
            check(code==sources(),"review code changed")
            check(shutil.disk_usage(HERE).free>RESERVE+LIMIT,"space before SUCCESS")
            emit("SUCCESS",result=result,elapsed=time.monotonic()-start)
        except BaseException as e:
            emit("STOP",exception=type(e).__name__,reason=str(e)[:300],
                 context=traceback.format_exc(limit=10)[-2200:],elapsed=time.monotonic()-start)
            raise


if __name__=="__main__":
    check(len(sys.argv)==1,"no inputs permitted")
    run()
