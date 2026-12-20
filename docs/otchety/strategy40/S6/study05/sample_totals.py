"""One author-only audit of previously signed small synthetic inputs, storing matrix summaries."""
import csv
from io import BytesIO,StringIO
import traceback
from publish_s605 import (versions,HERE,sha,checked_bytes,parse_entry,require,TEMP,room,GIB,MAX,
                          select,measure,journal,pd,write,directory_sync,KEYS)
from measure_s605 import WAVES
from summary_s605 import summarize
from check_totals import audit
from verify_samples import PIN,verify,LABELS

CODE=("sample_totals.py","aggregate_s605.py","check_totals.py","check_conditional.py","verify_samples.py",
      "AGGREGATES.md")
OUT=TEMP/"S605_sample_matrix_01"
LIMIT=24*1024**2


def sample(label,proof,old,emit):
    require(label in LABELS and label in WAVES,"artificial pair only")
    base=TEMP/("S605_"+label)
    raw=checked_bytes(base/"wave.jsonl")
    require(sha(raw)==WAVES[label],"fixture")
    log=list(map(parse_entry,raw.splitlines()))
    files,=[e["inventory"] for e in log if e["event"]=="PUBLISHED" and e["role"]=="author"]
    subset=select(files)
    signature=sha(str(sorted(subset.items())).encode())
    require(len(subset)==188 and signature==proof[0]["author"],"subset")
    emit("SUBSET",role="author",pin=signature,files=len(subset),label=label)
    root=base/"author"
    for k,v in subset.items():
        require(sha(checked_bytes(root/k))==v,"hash before reading")
    frames=measure("author",root,subset,emit)
    binary={k:t.to_parquet(index=False,compression="zstd") for k,t in frames.items()}
    cost=sum(len(v)+4096 for v in binary.values())+1048576
    require(cost==old["used"] and set(binary)==set(KEYS) and cost<MAX-LIMIT and
            {k:sha(v) for k,v in binary.items()}==old["files"],"14 tables")
    db={k:pd.read_parquet(BytesIO(v)) for k,v in binary.items()}
    result=summarize(root,subset,db,None)
    body={k:t.to_csv(index=False) for k,t in result.items()}
    seals={k:dict(rows=len(t),bytes=len(body[k].encode()),sha=sha(body[k].encode())) for k,t in result.items()}
    size=sum(len(raw.encode())+4096 for raw in body.values())+262144
    require(len(seals)==30 and seals==proof[1] and size<LIMIT,"CSV summaries")
    emit("CONFIRMED",files=30,bytes=size,parquet=cost,label=label)
    return cost,size,body


def attempt(body):
    data={k:list(csv.DictReader(StringIO(text))) for k,text in body.items()}
    n,delta=audit(data)
    failed=[]
    for key,field in (("time","filled"),("signals","keys"),("composition","K"),("V","k_a"),
                      ("matched","weight"),("omissions","active"),("support","status"),
                      ("sensitivity","original_sign"),("P","loss"),("orientation","buys"),
                      ("masks","n"),("days","net")):
        old=data[key][0][field]
        if field in ("status","active","original_sign"):
            change="invalid"
        elif field in ("weight","loss","n"):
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
    return dict(checks=n,worst=str(delta),blocked=failed)


def signatures():
    return {k:sha(checked_bytes(HERE/k)) for k in CODE}


def publish(payload,meta):
    require(room(TEMP)>8*GIB+MAX and OUT.resolve()==OUT,"location")
    OUT.mkdir()
    directory_sync(TEMP)
    for k,seal in meta.items():
        require(k.replace("_","").isalnum() and room(TEMP)>8*GIB+seal["bytes"]+4096,"path/space")
        require(write(OUT/(k+".csv"),payload[k].encode())==seal["sha"],"file")
    require(len(list(OUT.iterdir()))==30,"folder")


if __name__=="__main__":
    with (HERE/"totals01.jsonl").open("xb") as f:
        emit=journal(f)
        before=signatures()
        emit("START",code=before,calls=0,synthetic=PIN,limit=MAX,reserve=8*GIB)
        try:
            directory_sync(HERE)
            proofs=verify()
            raw=checked_bytes(HERE/"synthetic01.jsonl")
            require(sha(raw)==PIN,"synthetic")
            events=list(map(parse_entry,raw.splitlines()))
            old=[e for e in events if e["event"]=="SEALED" and e["role"]=="author"]
            require(len(old)==3 and not OUT.exists(),"receipt/target")
            used=total=0
            for label,record in zip(LABELS,old):
                require(room(TEMP)>8*GIB+MAX,"budget")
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
