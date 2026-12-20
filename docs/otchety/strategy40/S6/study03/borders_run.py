"""One already authorized aggregate supplement. Requires exact signed receipt hashes."""
from io import BytesIO
from pathlib import Path
import sys
import time

from publish_s603 import (ROLES,HERE,TEMP,PLAN,OUTPUT,require,sha,journal,pack,read,location,results,
                          parse_entry,checked_bytes,directory_sync,room,GIB,pd)
from borders_samples import pins,signed,LIMIT
from borders_s603 import agree

TEST="36fd783e3b974b546aa8a58bb7023aa4dcd42ab89bc3a60c5f59e4c4fc78e28e"
PROOF=HERE/"borders_samples02.jsonl"
TARGET=HERE/"borders01.jsonl"


def verify(path,key):
    raw=checked_bytes(path)
    require(sha(raw)==key,"hash "+path.name)
    return raw


def authorize(plan,pair,summary):
    proof=list(map(parse_entry,verify(PROOF,TEST).splitlines()))
    require(proof[0]["code"]==pins() and proof[-1]==dict(event="PASS",calls=0),"sample")
    spec=parse_entry(verify(PLAN,plan))
    start,end=map(parse_entry,verify(HERE/"pair01.jsonl",pair).splitlines())
    a,b=map(parse_entry,verify(HERE/"summary01.jsonl",summary).splitlines())
    require(a["event"]=="START" and a["plan"]==plan and a["pair"]==pair and b["event"]=="SUCCESS"
            and len(b["files"])==25 and start["event"]=="START" and start["plan"]==plan
            and end["event"]=="PASS" and all(e["calls"]==0 for e in (start,end,a,b)),"approvals")
    selected={}
    for role in ROLES:
        files=spec["files"][role]
        raw,inventory=results(role,plan)
        require(start["receipts"][role]==[raw,inventory] and len(files)==117,"receipt")
        selected[role]={name:files[name] for name in ("review/rights.parquet",location(files,"ALL","prefix"))}
        selected[role]["D.parquet"]=inventory["D.parquet"]
    return selected


def materialize(role,files):
    raw=read(TEMP/OUTPUT[role],files,"D.parquet")
    daily=pd.read_parquet(BytesIO(raw),columns=["i","t","d","net","xs"])
    return signed(TEMP/f"S603_{role}_01"/role,files,daily)


def run(plan,pair,summary):
    files=authorize(plan,pair,summary)
    digest=sha(checked_bytes(Path(__file__).resolve()))
    require(room(TEMP)>2*GIB+LIMIT,"budget")
    with TARGET.open("xb") as stream:
        emit=journal(stream)
        emit("START",plan=plan,pair=pair,summary=summary,proof=TEST,code=digest,pins=files,
             utc_ns=time.time_ns(),calls=0)
        try:
            directory_sync(HERE)
            sides=[materialize(r,files[r]) for r in ROLES]
            err=agree(*sides)
            require(files==authorize(plan,pair,summary) and digest==sha(checked_bytes(Path(__file__).resolve())),
                    "code or source drift")
            require(stream.tell()+len(pack(sides[0]))<LIMIT-8192,"size")
            emit("PASS",aggregate=sides[0],max_abs=err,utc_ns=time.time_ns(),calls=0)
        except BaseException as e:
            emit("ERROR",kind=type(e).__name__,utc_ns=time.time_ns(),calls=0)
            raise
    print(sha(checked_bytes(TARGET)))


if __name__=="__main__":
    run(*sys.argv[1:])
