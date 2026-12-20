"""An external STOP between a finished role and the next decision. Does not launch a role."""
import os
import shutil
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
from deadlines_s607 import require,decode,evaluate,enforce,positive
from service_s607 import ROLES,POSITIVE,sha,digest,packed,receipt,demo,run_info,metadata

HERE=Path(__file__).resolve().parent
TEMP=HERE.parents[4]/"data/run/strategy40/S6"
SOURCE=HERE.parent/"study07"/"positive_holds01.jsonl"
MODULES=("deadlines_s607.py","service_s607.py","guard_s607.py","test_guard_s607.py","LIMIT.md")
LIMIT=128*1024
MIB=1024**2


def get(path,pin,limit):
    require(path.is_file() and path.resolve(strict=True)==path and 0<path.stat().st_size<=limit,"fixed path")
    with path.open("rb") as f:
        raw=f.read(limit+1)
    require(0<len(raw)<=limit and len(raw)==path.stat().st_size and sha(raw)==digest(pin),"file SHA")
    return raw


def code():
    return {f:sha((HERE/f).read_bytes()) for f in MODULES}


def target(key):
    require(key in (*ROLES,"positive"),"closed scope")
    return HERE/("limit_"+key+"_01.jsonl")


def read_table(emit,kind,role,run,prior=None,go=None,release=None,author=None):
    require(role in ROLES and kind in ("positive","R"),"mode")
    path=TEMP/("S607_test_positive_01_"+role if kind=="positive" else "S607_"+role+"_01")
    report=path/role/"review"
    pub=run_info(get(path/"run.jsonl",run,8*MIB),role,kind,run,go,release,author)
    body=get(report/"SUCCESS.json",pub["review"],MIB)
    pin,n=metadata(body,pub,role,kind,prior)
    emit("SEALED",kind=kind,role=role,run=run,review=pub["review"],holds=pin,rows=n)
    raw=get(report/"holds.parquet",pin,256*MIB)
    return decode(raw,n),n


def prior_pass(raw,identity,release):
    first,sealed,counts,end=receipt(raw)
    require([x["event"] for x in (first,sealed,counts,end)]==["START","SEALED","COUNTS","PASS"] and
            all(x["calls"]==0 for x in (first,sealed,counts,end)),"missing author clearance")
    require(first["code"]==identity and first["scope"]=="author" and first["release"]==release
            and first["run"]==sealed["run"] and sealed["kind"]=="R" and sealed["role"]=="author"
            and sealed["rows"]==counts["total"]["rows"],"author proof")
    enforce(counts)
    return digest(first["run"])


def test_control(emit):
    refs=demo(get(SOURCE,POSITIVE,LIMIT))
    tables=[]
    reports=[]
    for role in ROLES:
        run,pin=refs[role]
        table,n=read_table(emit,"positive",role,run,prior=pin)
        data=evaluate(table,n)
        emit("COUNTS",role=role,**data)
        require(positive(data)=="STOP","long positive failed to stop")
        tables.append(table)
        reports.append(data)
    require(tables[0].equals(tables[1]) and reports[0]==reports[1],"role disagreement")
    return "CONTROL_OK"


def attempt(emit,identity,scope,run=None,go=None,release=None,previous=None):
    if scope=="positive":
        return test_control(emit)
    author=None
    if scope=="independent":
        author=prior_pass(get(target("author"),previous,LIMIT),identity,release)
    table,n=read_table(emit,"R",scope,run,go=go,release=release,author=author)
    data=evaluate(table,n)
    # No campaign, timestamp or result is disclosed, only mechanical counts.
    emit("COUNTS",total=data["total"],by_book_sha=sha(packed(data["books"])))
    enforce(data)
    return "PASS"


def arguments(args):
    require(args and args[0] in (*ROLES,"positive"),"target")
    key=args[0]
    required={"positive":0,"author":3,"independent":4}[key]
    require(len(args)==required+1,"arity")
    return dict(scope=key,**dict(zip(("run","go","release","previous"),map(digest,args[1:]))))


def run(args):
    spec=arguments(args)
    out=target(spec["scope"])
    identity=code()
    require(shutil.disk_usage(HERE).free>(9 if spec["scope"]=="author" else 6)*1024**3+LIMIT,"reserve")
    with out.open("xb") as f:
        def emit(event,**fields):
            line=packed(dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields))
            require(f.tell()+len(line)<=LIMIT and f.write(line)==len(line),"receipt size")
            f.flush()
            os.fsync(f.fileno())
        start=time.monotonic()
        emit("START",code=identity,**spec,control=POSITIVE if spec["scope"]=="positive" else None)
        try:
            event=attempt(emit,identity,**spec)
            require(code()==identity,"source changed")
            emit(event,elapsed=time.monotonic()-start)
        except BaseException as e:
            emit("STOP",exception=type(e).__name__,reason=str(e)[:250],elapsed=time.monotonic()-start)
            raise
    print(event,sha(out.read_bytes()))


if __name__=="__main__":
    run(sys.argv[1:])
