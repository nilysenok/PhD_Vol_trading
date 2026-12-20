"""Drive one complete generated pair through an injected SIG-like exit and sealed recovery."""
from pathlib import Path
import tempfile
import sys
import subprocess
import time
import os
import resource
import uuid
from collections import Counter
import pyarrow as pa
import pyarrow.parquet as pq

from forecast_s606_02 import signature,produce,plan
from load_s606 import HERE,ROLES,GIB,META,TEMP,SERVICE,checked_bytes,sha,journal,require,EXPECTED,CAP,OTHER
from rupture import add,room,encode,DEATH
from forecast import MARGIN
from c131_budget import CLEAN,SLOT,Budget,parse_entry,regular
from admission import probe
from c104_artifacts import directory_sync
sys.path.append(str(HERE.parent/"conflict"))
from meter_s605 import Meter,summarize


ACT=HERE.parents[1]/"S6_BUDGET06.md"
DECISION="c3937f2b65de880c7e4935fca93cb1e8b6c1dd5040cfaba95bed0b5115266851"
METER="48c0b48703716fc67da6d8398bd5330bfffaff2aa1bd01f7ed467da61ff1055e"
PRIOR="c1a5d107189c3d8b142d6fa4426f1a4f9d1a8b9d7dc0bc0761434abeed74ee6c"


def authorize():
    require(sha(checked_bytes(ACT))==DECISION,"budget approval")
    require(sha(checked_bytes(HERE.parent/"conflict"/"meter_s605.py"))==METER,"meter")
    return DECISION


def attest(base, seal, entries):
    # This operation writes only the emergency slot. It never invokes a callback.
    require(base.resolve(strict=True)==base and base.parent.parent==TEMP
            and base.name in ROLES and base.stat().st_ino==seal['root'],'root replaced')
    require(Budget.recover(base) is None,'prior emergency')
    b = Budget.__new__(Budget)
    b.root,b.identity = base,base.lstat()
    b.slot = base/'emergency.bin'
    b.blank = regular(b.slot)
    require(b.blank.st_ino==seal['inode'] and b.blank.st_blocks*512>=SLOT
            and checked_bytes(b.slot)==CLEAN,'slot')
    b.used = b.busy = False
    b.stopped = True
    b.write_fd,b.meter = os.write,b.available
    b.margin,b.estimate,b.observed,b.last = MARGIN,seal['estimate']+2*META,seal['observed'],seal['last']
    b._measure()
    before=b.last
    require(b.last>=CAP+seal['pending']+MARGIN and b.charged+MARGIN<=CAP,'emergency reserve')
    require(b._prefix()==seal['prefix'],'prefix changed')
    start = seal['start']
    path = base/'selected/lifecycle.jsonl'
    require(checked_bytes(path)==checked_bytes(path.parent/'START.json')==encode(start)
            and start['role']==base.name and start['name']=='LOAD' and start['status']=='START','journal')
    for i,e in enumerate(entries):
        body=checked_bytes(path.parent/f'{i:03}.parquet')
        require(sha(body)==e['sha'] and len(body)==e['logical'],'prefix payload')
        require(pq.ParquetFile(pa.BufferReader(body)).metadata.num_rows==e['rows'],'stored rows')
    b._measure()
    write_at=b.last
    require(write_at>=CAP+seal['pending']+MARGIN and b.charged+MARGIN<=CAP,'slot budget')
    event = {k:start[k] for k in ('role','run_id','attempt_id','provenance_sha256')}
    event.update(status='INTERRUPTED',prefix_sha256=sha(checked_bytes(path)))
    b.emergency(event)
    require(Budget.recover(base)==event and b._prefix()==seal['prefix'],'recovery mismatch')
    try:
        b.emergency(event)
    except ValueError as exc:
        require(str(exc)=='Already consumed','unexpected second refusal')
    else:
        raise ValueError('duplicate emergency')
    b._measure()
    require(b.charged<=CAP and b.last>=CAP+seal['pending'],'final reserve')
    return dict(terminal=event,charged=b.charged,observed=b.observed,estimated=b.estimate,
                before_recovery=before,before_slot=write_at,after_recovery=b.last,
                proof=sha(checked_bytes(b.slot)),prefix=seal['prefix'],logical=seal['logical'],
                remaining=CAP-b.charged,peak=seal['rss'],duplicate_rejected=True)


def forecast(pin):
    authorize()
    require(pin==HERE/"forecast02.jsonl" and sha(checked_bytes(pin))==PRIOR,"original envelope")
    require(pin.parent==HERE and pin.suffix==".jsonl","pin")
    events=list(map(parse_entry,checked_bytes(pin).splitlines()))
    require([e["event"] for e in events]==["START","PINS","SCHEMA","FORECAST","SCHEMA","FORECAST","FIT"],"forecast not admitted")
    require(events[1]["inputs"]==signature() and events[0]["matrix"]==EXPECTED,"forecast binding")
    require(events[0]["limit"]==events[0]["reserve"]==CAP and events[0]["other"]==OTHER,"reserves")
    results=events[3:6:2]
    for role,record in zip(ROLES,results):
        require(record==dict(event="FORECAST",**plan(role,record["entries"]))
                and GIB<record["reserved"]<=CAP and record["files"]==548 and record["rows"]==238173662,"forecast mismatch")
    return results


def worker(root,role,pin):
    require(root.resolve()==root and root.parent==TEMP and root.name.startswith("s606-load01-")
            and role in ROLES,"generated workspace only")
    expected=forecast(pin)[ROLES.index(role)]
    changes=[]
    entries,data=produce(role,lambda name,**kw:changes.append(dict(event=name,**kw)))
    previous=list(map(parse_entry,checked_bytes(pin).splitlines()))
    require(changes==[previous[2+2*ROLES.index(role)]],"generated schema mismatch")
    require(expected["entries"]==entries,"changed serialized bytes")
    pending=OTHER+(CAP if role==ROLES[0] else 0)
    base=root/role
    require(room(root)>=2*CAP+pending+META,"initial reserve")
    base.mkdir()
    directory_sync(root)
    b=Meter(base,limit=CAP,reserve=CAP,pending=pending)
    try:
        publish(base,root,role,pin,b,entries,data)
    except BaseException:
        b._measure()
        print(encode(dict(charged=b.charged,observed=b.observed,estimate=b.estimate,
                          logical=b.logical,free=b.last,prefix=b._prefix(),initial=b.initial,trace=b.trace())).decode(),flush=True)
        raise


def publish(base,root,role,pin,b,entries,data):
    leftover=sum(e["charge"] for e in entries)
    b.plan(leftover+SERVICE-2*1024**2)
    identity=dict(run_id=uuid.uuid4().hex,role=role,provenance_sha256=sha(checked_bytes(pin)))
    boot=dict(**identity,status="START",attempt_id="BOOT",name="BOOT",scope="S606_LOAD01")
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
        b.index=i
        leftover-=entry["charge"]
        b.plan(leftover+1024**2)
        target=selected/f"{i:03}.parquet"
        add(b,target,entry,payload,saved)
        require(regular(target).st_size==entry["logical"],"payload length")
    require(leftover==0 and len(saved)==len(entries)==len({s.st_ino for _,_,s in saved}),"incomplete")
    b.index=-2
    b.plan(0)
    tally=Counter(idx for idx,_ in b.steps if idx>=0)
    require(tally=={i:3 for i in range(len(entries))},"incomplete meter")
    seal=dict(start=attempt,prefix=b._prefix(),inode=b.blank.st_ino,root=b.identity.st_ino,
              estimate=b.estimate,observed=b.observed,initial=b.initial,last=b.last,trace=b.trace(),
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
    require(dest.parent==HERE and dest.name=="crash01.jsonl" and pin==HERE/"forecast02.jsonl","proof destination")
    now=time.monotonic()
    runner=sha(checked_bytes(Path(__file__).resolve()))
    with dest.open("xb") as f:
        emit=journal(f)
        emit("START",runner=runner,forecast=PRIOR,decision=DECISION,limit=CAP,reserve=CAP,additional=OTHER,calls=0)
        try:
            expected=forecast(pin)
            emit("FIT",charges=[x["reserved"] for x in expected],under=CAP)
            require(room(TEMP)>=OTHER+3*CAP+3*META,"initial reserve")
            root=Path(tempfile.mkdtemp(dir=TEMP,prefix="s606-load01-"))
            emit("ROOT",path=str(root))
            for role,item in zip(ROLES,expected):
                begin=time.monotonic()
                emit("LOAD_START",role=role,free=room(root))
                child=subprocess.run([sys.executable,"-B",__file__,"worker",str(root),role,str(pin)],
                                     capture_output=True,text=True,timeout=900)
                if child.returncode!=DEATH and child.stdout.strip():
                    emit("STOP",role=role,**parse_entry(child.stdout))
                require(child.returncode==DEATH,(child.returncode,child.stderr[-900:]))
                seal=parse_entry(checked_bytes(root/(role+".json")))
                require(seal["trace"]==summarize(seal["trace"]["encoded"],seal["initial"],
                                                seal["observed"],seal["last"]),"meter trace")
                require(seal["pending"]==OTHER+(CAP if role==ROLES[0] else 0),"S5 reserve")
                require(seal["start"]["provenance_sha256"]==sha(checked_bytes(pin)),"load binding")
                require(checked_bytes(root/role/"probe.bin")==checked_bytes(root/role/"clone.bin")
                        ==bytes(range(256))*256,"clone probe bytes")
                emit("CRASH",role=role,code=child.returncode,seal=seal,probe=True)
                recovered=attest(root/role,seal,item["entries"])
                try:
                    Budget(root/role,limit=CAP,reserve=CAP,pending=seal["pending"])
                except ValueError as exc:
                    require("New empty root required" in str(exc),"wrong repeat refusal")
                else:
                    raise ValueError("repeat of a consumed role")
                emit("RECOVERED",role=role,elapsed=time.monotonic()-begin,**recovered)
            require(all(Budget.recover(root/role)["status"]=="INTERRUPTED" for role in ROLES),"recovery")
            require(forecast(pin)==expected and runner==sha(checked_bytes(Path(__file__))),"forecast change")
            emit("PASS",elapsed=time.monotonic()-now,retained=str(root))
        except BaseException as e:
            emit("ERROR",message=repr(e),elapsed=time.monotonic()-now)
            raise


if __name__=="__main__":
    if len(sys.argv)==5 and sys.argv[1]=="worker":
        worker(Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
    else:
        run(*(Path(x).absolute() for x in sys.argv[1:]))
