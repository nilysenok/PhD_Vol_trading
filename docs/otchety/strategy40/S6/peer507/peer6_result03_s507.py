"""Preserve both stops. Normalize four expected header containers before the 02 checks."""
import sys
import time
import traceback
import zlib
import peer6_result02_s507 as d
from peer6_result02_s507 import files,base,sha,packed,check,parse

BOUND="af1b9cd637d74e6feca5cc63fd40a346ea0900394747fa3cbc355f39357a9f6a"
STOP="45547e12ac38382332c5d3776f90022d933abb45f4562bd09dccbf4a6787b1f9"
NEW=("peer6_result03_s507.py","test_peer6_result03_s507.py","READ03.md")
OUT=files.HERE/"result03.jsonl"


def code():
    pins=d.code()
    check(len(pins)==35 and sha(packed(pins))==BOUND,"35 bindings")
    check(not set(NEW)&set(pins),"separate method")
    return {**pins,**{k:sha(files.checked(files.HERE/k,2**20)) for k in NEW}}


def adapt(keys):
    matrix=keys["matrix"].copy()
    for k in d.tokens.FIELDS:
        seq=matrix[k]
        check(type(seq) is tuple,"model layout "+k)
        matrix[k]=list(seq)
    return {**keys,"matrix":matrix}


def stopped(raw):
    check(sha(raw)==STOP,"02 SHA")
    start,sealed,stop=map(parse,raw.splitlines())
    check([x["event"] for x in (start,sealed,stop)]==["START","SEALED","STOP"]
          and all(x["calls"]==0 for x in (start,sealed,stop)),"02 sequence")
    check(start["manifest"]==base.delivery.HASH and start["prior"]==d.diag.STOP
          and start["diagnostic"]==d.DIAG and start["trial"]=="02" and sha(packed(start["code"]))==BOUND
          and stop["reason"]=="layout complete","02 bindings")
    return sealed["files"]


def read(emit):
    prior=stopped(files.checked(d.RECEIPT,files.LIMIT,STOP))
    files.checked(base.JOURNAL,files.LIMIT,d.diag.STOP)
    diagnostic=files.checked(d.diag.OUT,files.LIMIT,d.DIAG)
    texts={k:files.checked(files.SRC/k,2**20,h) for k,h in files.TEXTS.items()}
    keys=d.verified_text(texts["headers07/headers01.jsonl"],texts["report07/UNITS.md"])
    src=files.SRC/"report07"
    journal=base.check_blob(src/(base.INPUT+".jsonl"),base.delivery.HASH)
    refs=base.delivery.journal(journal)
    check(refs==prior,"44 seals in 02")
    proofs=d.previous(diagnostic,refs)
    blobs={}
    for name,pin in sorted(refs.items()):
        blob=files.checked(src/base.INPUT/(name+".jsonl.gz"),pin["bytes"],pin["sha"])
        check(len(blob)==pin["bytes"],"gzip size "+name)
        blobs[name]=blob
    emit("SEALED",files=refs,packed_bytes=sum(map(len,blobs.values())))
    data=d.decode(refs,blobs,adapt(keys),proofs)
    emit("DECODED",rows={k:len(data[k]) for k in sorted(data)},
         plain_bytes=sum(t["plain_bytes"] for t in refs.values()),
         proofs={k:x["detail"] for k,x in proofs.items()})
    return data


def run():
    check(sys.version_info[:3]==(3,9,6) and zlib.ZLIB_VERSION==zlib.ZLIB_RUNTIME_VERSION=="1.2.12","versions")
    base.space()
    pins=code()
    with OUT.open("xb") as f:
        emit=lambda event,**kwargs:files.log(f,event,**kwargs)
        start=time.monotonic()
        emit("START",trial="03",mode="R",code=pins,texts=files.TEXTS,manifest=base.delivery.HASH,
             commit=base.COMMIT,prior=d.diag.STOP,diagnostic=d.DIAG,second=STOP,limit=files.LIMIT,
             reserve=base.RESERVE,N=base.delivery.COUNT)
        try:
            rows=read(emit)
            result=base.review(rows)
            check(code()==pins,"source drift")
            base.space()
            check(f.tell()+len(packed(result))+4096<=files.LIMIT,"terminal space")
            emit("SUCCESS",result=result,elapsed=time.monotonic()-start)
        except BaseException as e:
            emit("STOP",exception=type(e).__name__,reason=str(e)[:300],
                 context=traceback.format_exc(limit=10)[-2200:],elapsed=time.monotonic()-start)
            raise


if __name__=="__main__":
    check(len(sys.argv)==1,"no inputs permitted")
    run()
