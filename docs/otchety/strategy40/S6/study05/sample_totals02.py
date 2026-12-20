"""Second authorized synthetic-only audit following the recorded reader failure."""
from sample_totals import (HERE,KEYS,MAX,GIB,TEMP,LABELS,CODE as OLD,sha,checked_bytes,require,
                           PIN,verify,versions,parse_entry,journal,directory_sync,room,write,
                           LIMIT,traceback,sample,attempt)

CODE=(*OLD,"matched_keys.py","test_keys.py","CHECK02.md","sample_totals02.py")
OUT=TEMP/"S605_sample_matrix_02"
FAILED="8cc4664e78c228e1136d0a232d71da20ffcdf36269ad9401f0d9eddc0496e549"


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
    with (HERE/"totals02.jsonl").open("xb") as f:
        emit=journal(f)
        before=signatures()
        emit("START",code=before,calls=0,synthetic=PIN,failed=FAILED,limit=MAX,reserve=8*GIB)
        try:
            directory_sync(HERE)
            proofs=verify()
            raw=checked_bytes(HERE/"synthetic01.jsonl")
            require(sha(raw)==PIN,"synthetic")
            events=list(map(parse_entry,raw.splitlines()))
            old=[e for e in events if e["event"]=="SEALED" and e["role"]=="author"]
            require(len(old)==3 and not OUT.exists(),"receipt/target")
            failure=checked_bytes(HERE/"totals01.jsonl")
            require(sha(failure)==FAILED,"prior attempt")
            lines=list(map(parse_entry,failure.splitlines()))
            used,total=1199869,1568930
            require(lines[-1]["event"]=="ERROR" and lines[-2]["event"]=="CONFIRMED" and
                    (used,total)==(lines[-2]["parquet"],lines[-2]["bytes"]),"prior budget")
            emit("PRIOR",parquet=used,csv=total)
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
