"""Drive one complete generated pair through an injected SIG-like exit and sealed recovery."""
from pathlib import Path
import tempfile
import sys
import subprocess
import time
import os
import resource
import uuid

from load_s6 import (signature,produce,plan,HERE,ROLES,GIB,META,TEMP,SERVICE,
                     checked_bytes,sha,journal,require,EXPECTED)
from rupture import add,attest,room,encode,DEATH
from c104_artifacts import directory_sync
from c131_budget import Budget,parse_entry


def forecast(pin):
    require(pin.parent==HERE and pin.suffix==".jsonl","pin")
    events=list(map(parse_entry,checked_bytes(pin).splitlines()))
    require([e["event"] for e in events]==["START","FORECAST","FORECAST","FIT"],"forecast not admitted")
    require(events[0]["inputs"]==signature() and events[0]["edge"]==EXPECTED,"forecast binding")
    results=events[1:3]
    for role,record in zip(ROLES,results):
        require(record==dict(event="FORECAST",**plan(role,record["entries"]))
                and record["reserved"]<=GIB and record["files"]==244,"forecast mismatch")
    return results


def worker(root,role,pin):
    require(root.resolve()==root and root.parent==TEMP and root.name.startswith("s601-load-")
            and role in ROLES,"generated workspace only")
    expected=forecast(pin)[ROLES.index(role)]
    entries,data=produce(role)
    require(expected["entries"]==entries,"changed serialized bytes")
    pending=GIB if role==ROLES[0] else 0
    base=root/role
    require(room(root)>=2*GIB+pending+META,"initial reserve")
    base.mkdir()
    directory_sync(root)
    b=Budget(base,pending=pending)
    leftover=sum(e["charge"] for e in entries)
    b.plan(leftover+SERVICE-2*1024**2)
    identity=dict(run_id=uuid.uuid4().hex,role=role,provenance_sha256=sha(checked_bytes(pin)))
    boot=dict(**identity,status="START",attempt_id="BOOT",name="BOOT",scope="S601_LOAD")
    b.write(base/"boot.jsonl",encode(boot))
    selected=base/"selected"
    b.mkdir(selected)
    attempt=dict(**identity,status="START",attempt_id=uuid.uuid4().hex,name="LOAD")
    b.write(selected/"lifecycle.jsonl",encode(attempt))
    b.write(selected/"START.json",encode(attempt))
    b.write(base/"load.csv",(",".join(attempt.values())+"\n").encode())
    b.plan(leftover+1024**2)
    b.write(base/"service.bin",bytes(range(256))*49152)
    saved=[]
    for i,(entry,payload) in enumerate(zip(entries,data)):
        leftover-=entry["charge"]
        b.plan(leftover+1024**2)
        add(b,selected/f"{i:03}.parquet",entry,payload,saved)
    require(leftover==0 and len(saved)==len(entries)==len({s.st_ino for _,_,s in saved}),"incomplete")
    b.plan(0)
    seal=dict(start=attempt,prefix=b._prefix(),inode=b.blank.st_ino,root=b.identity.st_ino,
              estimate=b.estimate,observed=b.observed,initial=b.initial,last=b.last,
              pending=b.pending,logical=b.logical,free=room(base),
              rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with b.operation(2*META,2*META):
        with (root/(role+".json")).open("xb") as f:
            raw=encode(seal)
            require(len(raw)<=META and f.write(raw)==len(raw),"receipt")
            f.flush()
            os.fsync(f.fileno())
        directory_sync(root)
    os._exit(DEATH)


def run(pin,dest):
    require(dest.parent==HERE and dest.suffix==".jsonl","proof destination")
    now=time.monotonic()
    with dest.open("xb") as f:
        emit=journal(f)
        emit("START",runner=sha(checked_bytes(Path(__file__))),forecast=sha(checked_bytes(pin)),calls=0)
        try:
            expected=forecast(pin)
            require(room(TEMP)>=3*GIB+3*META,"initial reserve")
            root=Path(tempfile.mkdtemp(dir=TEMP,prefix="s601-load-"))
            emit("ROOT",path=str(root))
            for role,item in zip(ROLES,expected):
                emit("LOAD_START",role=role,free=room(root))
                child=subprocess.run([sys.executable,"-B",__file__,"worker",str(root),role,str(pin)],
                                     capture_output=True,text=True,timeout=900)
                require(child.returncode==DEATH,(child.returncode,child.stderr[-900:]))
                seal=parse_entry(checked_bytes(root/(role+".json")))
                require(seal["start"]["provenance_sha256"]==sha(checked_bytes(pin)),"load binding")
                emit("CRASH",role=role,code=child.returncode,seal=seal)
                emit("RECOVERED",role=role,**attest(root/role,seal,item["entries"]))
            require(all(Budget.recover(root/role)["status"]=="INTERRUPTED" for role in ROLES),"recovery")
            require(forecast(pin)==expected,"forecast change")
            emit("PASS",elapsed=time.monotonic()-now,retained=str(root))
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise


if __name__=="__main__":
    if len(sys.argv)==5 and sys.argv[1]=="worker":
        worker(Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
    else:
        run(*(Path(x).absolute() for x in sys.argv[1:]))
