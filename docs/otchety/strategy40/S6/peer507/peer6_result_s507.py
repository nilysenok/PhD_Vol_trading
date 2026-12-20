"""One fixed S507 release, no path or trial selection. Wait for authorization before invocation."""
import shutil
import subprocess
import sys
import time
import traceback
import zlib
import matrix_s507 as files
import peer6_matrix03_s507 as previous
import peer6_delivery_s507 as delivery
from peer6_review_s507 import review
from model_s507 import check,verified_text,COLUMNS

OLD="725b57b7e98426800e6d9b4f974a219a205ed98b1ec194458cf94c6d79a42b74"
NEW=("peer6_delivery_s507.py","peer6_review_s507.py","peer6_result_s507.py",
     "test_peer6_delivery_s507.py","test_peer6_review_s507.py","test_peer6_result_s507.py","READ.md")
JOURNAL=files.HERE/"result01.jsonl"
INPUT="published507_R_01"
COMMIT="c1c1aa20f"
RESERVE=10*1024**3


def code():
    pins=previous.code()
    check(len(pins)==21 and files.sha(files.packed(pins))==OLD,"original 21 pins")
    check(not set(NEW)&set(pins),"separate method")
    return {**pins,**{name:files.sha(files.checked(files.HERE/name,2**20)) for name in NEW}}


def check_blob(path,pin):
    check(files.sha(subprocess.check_output(["git","show",COMMIT+":"+str(path.relative_to(files.PROJECT))],
                                            cwd=files.PROJECT))==pin,"Git journal")
    return files.checked(path,2**20,pin)


def read(emit):
    texts={k:files.checked(files.SRC/k,2**20,h) for k,h in files.TEXTS.items()}
    keys=verified_text(texts["headers07/headers01.jsonl"],texts["report07/UNITS.md"])
    base=files.SRC/"report07"
    raw=check_blob(base/(INPUT+".jsonl"),delivery.HASH)
    refs=delivery.journal(raw)
    blobs={}
    for k in sorted(COLUMNS):
        spec=refs[k]
        blob=files.checked(base/INPUT/(k+".jsonl.gz"),spec["bytes"],spec["sha"])
        check(len(blob)==spec["bytes"],"gzip size "+k)
        blobs[k]=blob
    emit("SEALED",files=refs,packed_bytes=sum(map(len,blobs.values())))
    data=delivery.decode(refs,blobs,keys)
    emit("DECODED",rows={k:len(data[k]) for k in sorted(COLUMNS)},
         plain_bytes=sum(t["plain_bytes"] for t in refs.values()))
    return data


def space():
    check(shutil.disk_usage(files.HERE).free>RESERVE+files.LIMIT,"disk reservation")


def run():
    check(sys.version_info[:3]==(3,9,6) and zlib.ZLIB_VERSION==zlib.ZLIB_RUNTIME_VERSION=="1.2.12","versions")
    space()
    pins=code()
    with JOURNAL.open("xb") as f:
        def emit(event,**items):
            files.log(f,event,**items)
        start=time.monotonic()
        emit("START",trial="01",mode="R",code=pins,texts=files.TEXTS,manifest=delivery.HASH,
             commit=COMMIT,limit=files.LIMIT,reserve=RESERVE,N=delivery.COUNT)
        try:
            rows=read(emit)
            result=review(rows)
            check(code()==pins,"source drift")
            space()
            check(f.tell()+len(files.packed(result))+4096<=files.LIMIT,"terminal space")
            emit("SUCCESS",result=result,elapsed=time.monotonic()-start)
        except BaseException as e:
            emit("STOP",exception=type(e).__name__,reason=str(e)[:300],
                 context=traceback.format_exc(limit=10)[-2200:],elapsed=time.monotonic()-start)
            raise


if __name__=="__main__":
    check(len(sys.argv)==1,"no inputs permitted")
    run()
