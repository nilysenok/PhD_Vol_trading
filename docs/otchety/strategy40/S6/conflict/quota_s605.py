"""Drive one complete generated pair through an injected SIG-like exit and sealed recovery."""
from pathlib import Path
import tempfile
import sys
import subprocess
import time
import os
import resource
import uuid

from load_s605 import (signature,produce,plan,HERE,ROLES,GIB,META,TEMP,SERVICE,
                     checked_bytes,sha,journal,require,EXPECTED)
from rupture import add,room,encode,DEATH
from quota_s6 import attest
from admission import probe
from c131_budget import regular
from c104_artifacts import directory_sync
from c131_budget import Budget,parse_entry


CAP=2*GIB
OTHER=6*GIB
PRIOR="e01d5ed7f41004e7b551e4aadbcd15653f413bb5b0ca5dc33c228e1fbe97870b"
ACT=HERE.parents[1]/"S6_BUDGET05.md"
DECISION="b36e7c1388058964e22ee7d365f03b3f0c22e12b444194b017c783be0e6fced1"


def authorize():
    require(sha(checked_bytes(ACT))==DECISION,"budget approval")
    return DECISION


def forecast(pin):
    authorize()
    require(pin==HERE/"forecast01.jsonl" and sha(checked_bytes(pin))==PRIOR,"original envelope")
    require(pin.parent==HERE and pin.suffix==".jsonl","pin")
    events=list(map(parse_entry,checked_bytes(pin).splitlines()))
    require([e["event"] for e in events]==["START","FORECAST","FORECAST","FIT"],"forecast not admitted")
    require(events[0]["inputs"]==signature() and events[0]["matrix"]==EXPECTED,"forecast binding")
    results=events[1:3]
    for role,record in zip(ROLES,results):
        require(record==dict(event="FORECAST",**plan(role,record["entries"]))
                and GIB<record["reserved"]<=CAP and record["files"]==397,"forecast mismatch")
    return results


def worker(root,role,pin):
    require(root.resolve()==root and root.parent==TEMP and root.name.startswith("s605-load01-")
            and role in ROLES,"generated workspace only")
    expected=forecast(pin)[ROLES.index(role)]
    entries,data=produce(role)
    require(expected["entries"]==entries,"changed serialized bytes")
    pending=OTHER+(CAP if role==ROLES[0] else 0)
    base=root/role
    require(room(root)>=2*CAP+pending+META,"initial reserve")
    base.mkdir()
    directory_sync(root)
    b=Budget(base,limit=CAP,reserve=CAP,pending=pending)
    try:
        publish(base,root,role,pin,b,entries,data)
    except BaseException:
        b._measure()
        print(encode(dict(charged=b.charged,observed=b.observed,estimate=b.estimate,
                          logical=b.logical,free=b.last,prefix=b._prefix())).decode(),flush=True)
        raise


def publish(base,root,role,pin,b,entries,data):
    leftover=sum(e["charge"] for e in entries)
    b.plan(leftover+SERVICE-2*1024**2)
    identity=dict(run_id=uuid.uuid4().hex,role=role,provenance_sha256=sha(checked_bytes(pin)))
    boot=dict(**identity,status="START",attempt_id="BOOT",name="BOOT",scope="S605_LOAD")
    b.write(base/"boot.jsonl",encode(boot))
    probe(b)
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
        target=selected/f"{i:03}.parquet"
        add(b,target,entry,payload,saved)
        require(regular(target).st_size==entry["logical"],"payload length")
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
    require(dest.parent==HERE and dest.name=="crash01.jsonl" and pin==HERE/"forecast01.jsonl","proof destination")
    now=time.monotonic()
    runner=sha(checked_bytes(Path(__file__)))
    with dest.open("xb") as f:
        emit=journal(f)
        emit("START",runner=runner,forecast=sha(checked_bytes(pin)),decision=DECISION,limit=CAP,reserve=CAP,additional=OTHER,calls=0)
        try:
            expected=forecast(pin)
            emit("FIT",charges=[x["reserved"] for x in expected],under=CAP)
            require(room(TEMP)>=OTHER+3*CAP+3*META,"initial reserve")
            root=Path(tempfile.mkdtemp(dir=TEMP,prefix="s605-load01-"))
            emit("ROOT",path=str(root))
            for role,item in zip(ROLES,expected):
                emit("LOAD_START",role=role,free=room(root))
                child=subprocess.run([sys.executable,"-B",__file__,"worker",str(root),role,str(pin)],
                                     capture_output=True,text=True,timeout=900)
                if child.returncode!=DEATH and child.stdout.strip():
                    emit("STOP",role=role,**parse_entry(child.stdout))
                require(child.returncode==DEATH,(child.returncode,child.stderr[-900:]))
                seal=parse_entry(checked_bytes(root/(role+".json")))
                require(seal["pending"]==OTHER+(CAP if role==ROLES[0] else 0),"S5 reserve")
                require(seal["start"]["provenance_sha256"]==sha(checked_bytes(pin)),"load binding")
                require(checked_bytes(root/role/"probe.bin")==checked_bytes(root/role/"clone.bin")
                        ==bytes(range(256))*256,"clone probe bytes")
                emit("CRASH",role=role,code=child.returncode,seal=seal,probe=True)
                emit("RECOVERED",role=role,**attest(root/role,seal,item["entries"]))
            require(all(Budget.recover(root/role)["status"]=="INTERRUPTED" for role in ROLES),"recovery")
            require(forecast(pin)==expected and runner==sha(checked_bytes(Path(__file__))),"forecast change")
            emit("PASS",elapsed=time.monotonic()-now,retained=str(root))
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise


if __name__=="__main__":
    if len(sys.argv)==5 and sys.argv[1]=="worker":
        worker(Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
    else:
        run(*(Path(x).absolute() for x in sys.argv[1:]))
