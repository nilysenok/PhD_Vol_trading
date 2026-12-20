"""One separate receipt, preserving 01 and comparing the exact diagnostic counters."""
import sys
import time
import traceback
import zlib
import peer6_diagnostic_s507 as diag
from peer6_diagnostic_s507 import files,base,tokens,sha,packed
from codec_s507 import inflate,restore,parse
from model_s507 import check,COLUMNS,verified_text

PRIOR="92ee93f93414e5916d1dc3d4123138366df2a76c943fe7bac63ae2154d39f6a9"
DIAG="fc8c0ed83911dd865cd25b92dbccc38fd27188790a21b85c3cc3c2dc869c789c"
NEW=("peer6_result02_s507.py","test_peer6_result02_s507.py","READ02.md")
RECEIPT=files.HERE/"result02.jsonl"


def code():
    pins=diag.code()
    check(len(pins)==32 and sha(packed(pins))==PRIOR,"32 bindings")
    return {**pins,**{k:sha(files.checked(files.HERE/k,2**20)) for k in NEW}}


def previous(raw,refs):
    check(sha(raw)==DIAG,"diagnostic pin")
    rows=list(map(parse,raw.splitlines()))
    check([x["event"] for x in rows]==["START","SEALED",*(["PROVED"]*4),"SUCCESS"]
          and all(x["calls"]==0 for x in rows),"diagnostic sequence")
    begin=rows[0]
    check(begin["manifest"]==base.delivery.HASH and begin["prior"]==diag.STOP and
          sha(packed(begin["code"]))==PRIOR and begin["scope"]==tokens.FIELDS,"diagnostic bindings")
    check(rows[1]["files"]=={k:refs[k] for k in tokens.FIELDS},"four seals")
    proofs={x["table"]:x for x in rows[2:-1]}
    check(set(proofs)==set(tokens.FIELDS),"four controls")
    return proofs


def decode(refs,blobs,layouts,proofs):
    check(set(refs)==set(blobs)==COLUMNS,"inventory")
    for k,b in blobs.items():
        check(sha(b)==refs[k]["sha"] and len(b)==refs[k]["bytes"],"gzip SHA or size "+k)
    out={}
    for k in sorted(refs):
        spec=refs[k]
        blob=blobs[k]
        if k in tokens.FIELDS:
            raw=inflate(blob,spec)
            check(parse(raw.split(b"\n",1)[0])["columns"]==layouts["matrix"][k],"layout "+k)
            data,stats=tokens.inspect(k,raw,spec)
            check(len(data)==proofs[k]["rows"] and stats==proofs[k]["detail"],"signed check "+k)
            out[k]=data
        elif k=="trades":
            out[k]=base.delivery.trades(blob,spec,layouts)
        else:
            out[k]=restore(blob,spec,layouts["matrix"][k])
    return out


def read(emit):
    files.checked(base.JOURNAL,files.LIMIT,diag.STOP)
    prior=files.checked(diag.OUT,files.LIMIT,DIAG)
    texts={k:files.checked(files.SRC/k,2**20,h) for k,h in files.TEXTS.items()}
    keys=verified_text(texts["headers07/headers01.jsonl"],texts["report07/UNITS.md"])
    src=files.SRC/"report07"
    journal=base.check_blob(src/(base.INPUT+".jsonl"),base.delivery.HASH)
    refs=base.delivery.journal(journal)
    proofs=previous(prior,refs)
    blobs={}
    for name,pin in sorted(refs.items()):
        blob=files.checked(src/base.INPUT/(name+".jsonl.gz"),pin["bytes"],pin["sha"])
        check(len(blob)==pin["bytes"],"gzip size "+name)
        blobs[name]=blob
    emit("SEALED",files=refs,packed_bytes=sum(map(len,blobs.values())))
    data=decode(refs,blobs,keys,proofs)
    emit("DECODED",rows={k:len(data[k]) for k in sorted(data)},
         plain_bytes=sum(t["plain_bytes"] for t in refs.values()),
         proofs={k:x["detail"] for k,x in proofs.items()})
    return data


def run():
    check(sys.version_info[:3]==(3,9,6) and zlib.ZLIB_VERSION==zlib.ZLIB_RUNTIME_VERSION=="1.2.12","versions")
    base.space()
    pins=code()
    with RECEIPT.open("xb") as f:
        emit=lambda event,**kwargs:files.log(f,event,**kwargs)
        start=time.monotonic()
        emit("START",trial="02",mode="R",code=pins,texts=files.TEXTS,manifest=base.delivery.HASH,
             commit=base.COMMIT,prior=diag.STOP,diagnostic=DIAG,limit=files.LIMIT,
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
