"""A fixed receipt, a header-only document and a bounded audit log. No table access."""
import sys
import os
import traceback
from datetime import datetime,timezone
from decimal import Decimal
from peer6_headers_s607 import variants,render
from peer6_sample_s607 import HERE,KEYS,PIN,PATHS,BINDING,LABELS,MAX,LIMIT,GIB,pack,sha,write,checked_bytes,parse_entry
from verify_samples import ALL,SIZES,digest
from peer6_totals_s607 import require

SOURCE="61dbce43baf6228a4a9df32cf801c6175c55b744fc93b28e4e4d165b28b39d32"
CODE="50a3643c8fb2b0d6d404e62537d1f95a2bf963f2eed32ae89ec4f96eb316b317"
RENDER="6e331be4a74a18507cdf076eb4c7b77843f6c1da083ad45c0bb298b305feec15"
FIELDS=("time.filled funnel.n composition.K V.k_a matched.weight omissions.active support.status "
        "sensitivity.original_sign P.loss O.dates masks.n days.net tests.passed entry_bridge.net_entry "
        "effects.delta joint.dates threshold.balance trimmed.removed sensitivity.exact_right").split()


def audit(rows):
    require(len(rows)==165 and len(KEYS)==16,"receipt length")
    source=rows[0]
    require(source["event"]=="START" and source["role"]=="author" and source["calls"]==0 and
            source["synthetic"]==PIN and source["binding"]==BINDING and source["limit"]==MAX and
            source["reserve"]==5*GIB and sha(pack(source["code"]))==CODE,"origin")
    stream=iter(rows[1:])
    summary=[]
    used=total=0
    for label in LABELS:
        record=next(stream)
        require(record["event"]=="SUBSET" and record["role"]=="author" and record["files"]==283
                and digest(record["pin"]) and record["label"]==label,"projection")
        require(next(stream)==dict(event="BOUND",role="author",count=283,calls=0),"preflight")
        for path in PATHS:
            for tag in ("BEGIN","DONE"):
                require(next(stream)==dict(event=tag,name=path),"name order")
        hdr=next(stream)
        require(hdr["event"]=="CONFIRMED" and hdr["label"]==label and
                hdr["files"]==51 and hdr["parquet"]>0 and hdr["bytes"]>0,"header receipt")
        used+=hdr["parquet"]
        total+=hdr["bytes"]
        result=next(stream)
        d=Decimal(result["worst_fraction"])
        require(result["event"]=="AUDIT" and result["label"]==label and result["checks"]>0 and
                result["blocked"]==FIELDS and d.is_finite() and 0<=d<=Decimal("2e-12"),"aggregate checks")
        summary.append({key:result[key] for key in ("label","checks","worst_fraction","rounded")})
    out=next(stream)
    files=out["files"]
    require(out["label"]=="matrix_01" and out["event"]=="SEALED" and set(files)==ALL and
            all(files[k]["rows"]==n for k,n in SIZES.items()) and
            all(digest(v["sha"]) and v["bytes"]>0 and v["rows"]>=0 for v in files.values()) and
            sum(x["rows"] for x in files.values())==66366,"matrix seal")
    require(total<LIMIT and used<MAX-LIMIT and
            list(stream)==[dict(event="PASS",calls=0,parquet=used,csv=total)],"terminal")
    return dict(audit=summary,variants=sum(map(len,variants(rows).values())),rejected=len(FIELDS)*len(LABELS))


def emit(f,event,**items):
    rec=pack(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**items))
    require(f.tell()+len(rec)<65536 and f.write(rec)==len(rec),"receipt limit")
    f.flush()
    os.fsync(f.fileno())


def main():
    code={n:sha(checked_bytes(HERE/n)) for n in
          ("peer6_headers_s607.py","peer6_receipt_s607.py","test_peer6_receipt_s607.py")}
    require(code["peer6_headers_s607.py"]==RENDER,"renderer")
    with (HERE/"headers01.jsonl").open("xb") as f:
        emit(f,"START",code=code,source=SOURCE)
        try:
            raw=checked_bytes(HERE/"totals01.jsonl")
            require(sha(raw)==SOURCE,"receipt SHA")
            rows=list(map(parse_entry,raw.splitlines()))
            summary=audit(rows)
            body=render(rows,SOURCE)
            require(len(body)<65536 and body==render(rows,SOURCE),"header length")
            pin=write(HERE/"HEADERS.md",body)
            require(checked_bytes(HERE/"HEADERS.md")==body,"exact header copy")
            emit(f,"PASS",size=len(body),document=pin,**summary)
        except BaseException as e:
            emit(f,"STOP",error=repr(e),trace=traceback.format_exc(limit=5))
            raise


if __name__=="__main__":
    require(len(sys.argv)==1,"no inputs permitted")
    main()
