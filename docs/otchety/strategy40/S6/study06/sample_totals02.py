"""Second check of the signed synthetic author projections after the inventory correction."""
import csv
from io import StringIO
import traceback
from publish_s606 import (versions,HERE,sha,checked_bytes,parse_entry,require,TEMP,room,GIB,MAX,
                          journal,write,directory_sync,PATHS)
from sample_totals import sample,CODE as CODE01
from check_totals02 import audit,NAMES
from verify_samples import PIN,verify,LABELS

STOP="9031911a42e4b6bac28c9afb2a23f1270b868dc8a96b5f0ad6d1fdc631371e44"
CODE=(*CODE01,"HEADERS.md","test_totals02.py","sample_totals02.py","check_totals02.py","SAMPLES02.md")
OUT=TEMP/"S606_sample_matrix_02"
LIMIT=24*1024**2


def previous():
    raw=checked_bytes(HERE/"totals01.jsonl")
    require(sha(raw)==STOP,"old receipt")
    records=list(map(parse_entry,raw.splitlines()))
    e,=[x for x in records if x["event"]=="CONFIRMED"]
    require(e["label"]=="cash_01" and e["files"]==39 and records[-1]["event"]=="ERROR" and
            records[0]["code"]=={k:sha(checked_bytes(HERE/k)) for k in CODE01},"old scope")
    return e["parquet"],e["bytes"]


def attempt(body):
    data={k:list(csv.DictReader(StringIO(text))) for k,text in body.items()}
    n,delta=audit(data)
    failed=[]
    for key,field in (("time","filled"),("funnel","n"),("composition","K"),("V","k_a"),
                      ("matched","weight"),("omissions","active"),("support","status"),
                      ("sensitivity","original_sign"),("P","loss"),("O","dates"),
                      ("masks","n"),("days","net"),("tests","passed")):
        old=data[key][0][field]
        if field in ("status","active","original_sign","passed"):
            change="invalid"
        elif field in ("weight","loss","n","dates"):
            change="-1"
        else:
            change=str(float(old)+1)
        data[key][0][field]=change
        try:
            audit(data)
        except (ValueError,ArithmeticError):
            failed.append(key)
        else:
            raise AssertionError("accepted corruption "+key)
        finally:
            data[key][0][field]=old
    return dict(checks=n,worst=str(delta),blocked=failed,books=len(NAMES),keys=len(data["V"]))


def signatures():
    return {k:sha(checked_bytes(HERE/k)) for k in CODE}


def publish(payload,meta):
    require(room(TEMP)>5*GIB+MAX and OUT.resolve()==OUT,"location")
    OUT.mkdir()
    directory_sync(TEMP)
    for k,seal in meta.items():
        require(k.replace("_","").isalnum() and room(TEMP)>5*GIB+seal["bytes"]+4096,"path/space")
        require(write(OUT/(k+".csv"),payload[k].encode())==seal["sha"],"file")
    require(len(list(OUT.iterdir()))==39 and
            all(sha(checked_bytes(OUT/(k+".csv")))==seal["sha"] for k,seal in meta.items()),"folder")
    directory_sync(OUT)


if __name__=="__main__":
    with (HERE/"totals02.jsonl").open("xb") as f:
        emit=journal(f)
        before=signatures()
        emit("START",code=before,calls=0,synthetic=PIN,previous=STOP,limit=MAX,reserve=5*GIB)
        try:
            directory_sync(HERE)
            proofs=verify()
            raw=checked_bytes(HERE/"synthetic01.jsonl")
            require(sha(raw)==PIN,"synthetic")
            events=list(map(parse_entry,raw.splitlines()))
            old=[e for e in events if e["event"]=="SEALED" and e["role"]=="author"]
            require(len(old)==3 and not OUT.exists(),"receipt/target")
            require(NAMES==tuple(PATHS),"method names")
            used,total=previous()
            emit("PRIOR",csv=total,parquet=used)
            for label,record in zip(LABELS,old):
                require(room(TEMP)>5*GIB+MAX,"budget")
                cost,size,body=sample(label,proofs[label],record,emit)
                used+=cost
                total+=size
                require(used<MAX-LIMIT and total<LIMIT,"cumulative")
                emit("AUDIT",label=label,**attempt(body))
            require(before==signatures() and events[0]["code"]==versions(),"source change")
            require(label=="matrix_01","output type")
            publish(body,proofs[label][1])
            emit("SEALED",files=proofs[label][1],label=label)
            emit("PASS",calls=0,parquet=used,csv=total)
        except BaseException as e:
            emit("ERROR",message=repr(e),traceback=traceback.format_exc(),calls=0)
            raise
