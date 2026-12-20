"""One author-only audit of previously signed small synthetic inputs, no writes of data."""
import csv
from io import StringIO
import traceback
from publish_s604 import (versions,pack,HERE,sha,checked_bytes,parse_entry,require,TEMP,room,GIB,MAX,
                          select,measure,journal)
from measure_s604 import WAVES
from summary_s604 import summarize
from check_totals import audit

PIN="c5e8d9c5f5b1ed34a995f0c078cca2b67711202744a037712c00e899338cefaf"
CODE=("sample_totals.py","aggregate_s604.py","check_totals.py","check_contrasts.py")


def sample(label,proof,emit):
    require(label in WAVES,"artificial pair only")
    base=TEMP/("S604_"+label)
    raw=checked_bytes(base/"wave.jsonl")
    require(sha(raw)==WAVES[label],"fixture")
    log=list(map(parse_entry,raw.splitlines()))
    files,=[e["inventory"] for e in log if e["event"]=="PUBLISHED" and e["role"]=="author"]
    subset=select(files)
    signature=sha(str(sorted(subset.items())).encode())
    require(len(subset)==216 and signature==proof[1]["keys"],"subset")
    emit("SUBSET",role="author",pin=signature,files=len(subset))
    for k,v in subset.items():
        require(sha(checked_bytes(base/"author"/k))==v,"hash before reading")
    root=base/"author"
    db=measure("author",root,subset,emit)
    size=sum(len(t.to_parquet(index=False,compression="zstd")) for t in db.values())
    require(size==proof[-1]["bytes"][0] and size+1048576<MAX-24*1024**2,"reproduction")
    result=summarize(root,subset,db)
    body={k:t.to_csv(index=False) for k,t in result.items()}
    seals={k:dict(rows=len(t),sha=sha(body[k].encode())) for k,t in result.items()}
    size=sum(len(raw.encode())+4096 for raw in body.values())+262144
    require(len(seals)==29 and seals==proof[-1]["summary"] and size<24*1024**2,"summaries")
    emit("CONFIRMED",files=29,bytes=size)
    return {k:list(csv.DictReader(StringIO(text))) for k,text in body.items()}


def attempt(data):
    n,delta=audit(data)
    failed=[]
    for key,field in (("time","filled"),("signals","n"),("composition","K"),("V","k_a"),
                      ("matched","weight"),("omissions","active"),("support","status"),
                      ("direct","sign"),("P","loss"),("clean","net")):
        old=data[key][0][field]
        if field=="status":
            change="PASS" if old=="INSUFFICIENT" else "INSUFFICIENT"
        elif field=="sign":
            change="" if old else "1"
        elif field in ("weight","loss"):
            change="-1"
        else:
            change=str(float(old)+1)
        data[key][0][field]=change
        try:
            audit(data)
        except ValueError:
            failed.append(key)
        else:
            raise AssertionError("accepted corruption "+key)
        finally:
            data[key][0][field]=old
    return dict(checks=n,worst=str(delta),blocked=failed)


def signatures():
    return {k:sha(checked_bytes(HERE/k)) for k in CODE}


if __name__=="__main__":
    with (HERE/"totals01.jsonl").open("xb") as f:
        emit=journal(f)
        before=signatures()
        emit("START",code=before,calls=0,synthetic=PIN)
        try:
            raw=checked_bytes(HERE/"synthetic01.jsonl")
            require(sha(raw)==PIN,"synthetic")
            events=list(map(parse_entry,raw.splitlines()))
            require(events[0]["code"]==versions() and events[-1]["event"]=="PASS","lineage")
            for n,label in enumerate(("cash_01","oracle_01","matrix_01")):
                chunk=events[1+82*n:1+82*(n+1)]
                require(chunk[0]["label"]==label and chunk[-1]["event"]=="MATCH" and
                        room(TEMP)>2*GIB+2*MAX,"budget")
                emit("FIXTURE",label=label)
                values=sample(label,chunk,emit)
                emit("AUDIT",**attempt(values))
            require(before==signatures() and events[0]["code"]==versions(),"source change")
            emit("PASS",calls=0)
        except BaseException as e:
            emit("ERROR",message=repr(e),traceback=traceback.format_exc(),calls=0)
            raise
