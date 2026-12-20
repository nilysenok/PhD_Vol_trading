"""One diagnostic, four fixed archives, no fallback to another path or a full run."""
import time
import traceback
import sys
import zlib
import peer6_result_s507 as base
import peer6_tokens_s507 as tokens
from model_s507 import check
from codec_s507 import inflate,sha,packed

files=base.files
OLD="3d3789b7ffb0f9a3bb23d13082b77a0c93c44ffa61bfab6d033e9eb072431c9e"
STOP="8faeaa8335cbd7660323b61e812db55200f7d2dea2c7269e43ab694b463cfd5f"
NEW=("peer6_tokens_s507.py","peer6_diagnostic_s507.py","test_peer6_tokens_s507.py","DIAG.md")
OUT=files.HERE/"diagnostic01.jsonl"


def code():
    pins=base.code()
    check(len(pins)==28 and sha(packed(pins))==OLD,"unchanged 01")
    return {**pins,**{k:sha(files.checked(files.HERE/k,2**20)) for k in NEW}}


def examine(emit):
    files.checked(base.JOURNAL,files.LIMIT,STOP)
    src=files.SRC/"report07"
    journal=base.check_blob(src/(base.INPUT+".jsonl"),base.delivery.HASH)
    seals=base.delivery.journal(journal)
    subset={k:seals[k] for k in tokens.FIELDS}
    raw={}
    for name,pin in subset.items():
        raw[name]=files.checked(src/base.INPUT/(name+".jsonl.gz"),pin["bytes"],pin["sha"])
        check(len(raw[name])==pin["bytes"],"gzip size")
    emit("SEALED",files=subset)
    for name,pin in subset.items():
        rows,details=tokens.inspect(name,inflate(raw[name],pin),pin)
        emit("PROVED",table=name,rows=len(rows),detail=details)


def run():
    check(sys.version_info[:3]==(3,9,6) and zlib.ZLIB_VERSION==zlib.ZLIB_RUNTIME_VERSION=="1.2.12","versions")
    base.space()
    pins=code()
    with OUT.open("xb") as f:
        emit=lambda event,**kwargs:files.log(f,event,**kwargs)
        start=time.monotonic()
        emit("START",code=pins,prior=STOP,manifest=base.delivery.HASH,scope=tokens.FIELDS,
             reserve=base.RESERVE,limit=files.LIMIT)
        try:
            examine(emit)
            check(code()==pins,"source drift")
            base.space()
            emit("SUCCESS",elapsed=time.monotonic()-start)
        except BaseException as e:
            emit("STOP",exception=type(e).__name__,reason=str(e)[:300],
                 context=traceback.format_exc(limit=10)[-2200:],elapsed=time.monotonic()-start)
            raise


if __name__=="__main__":
    check(len(sys.argv)==1,"no inputs permitted")
    run()
