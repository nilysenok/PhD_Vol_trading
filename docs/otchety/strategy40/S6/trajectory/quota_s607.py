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

from load_s607 import (signature,produce,plan,HERE,ROLES,GIB,META,TEMP,SERVICE,checked_bytes,sha,
                       journal,require,MATRIX,SCHEMA,CAP,OTHER,PRINTS,CHANGES,EXPECTED,LONG,BYTES,
                       fingerprint)
from rupture import add,room,encode,DEATH
from forecast import MARGIN
from c131_budget import CLEAN,SLOT,Budget,parse_entry,regular
from rupture import strict_clone
from c104_artifacts import directory_sync
sys.path.append(str(HERE.parent/"conflict"))
from meter_s605 import Meter,summarize


ACT=HERE.parents[1]/"S6_BUDGET07.md"
DECISION="d7dc4100c0a8d143faab59328bdb2b2660d7821cba0270a4c826601aae74e97b"
METER="48c0b48703716fc67da6d8398bd5330bfffaff2aa1bd01f7ed467da61ff1055e"
PRIOR="a8b612dadeecebbc60ba9344f8c541dfe2e36e4b97cfed7e523f665d5826f7e3"


CODE="79422dd65aed6fd417c952c87c62b3f37d57074572607412cbb94a4c9dbd15aa"
RUPTURE="286dd9267fac153a256fa985264b7dbf5832f0e248502e626c205932fe035813"


def authorize():
    require(sha(checked_bytes(ACT))==DECISION,"budget approval")
    require(sha(checked_bytes(HERE.parent/"conflict"/"meter_s605.py"))==METER,"meter")
    require(sha(checked_bytes(HERE.parent/"preflight"/"rupture.py"))==RUPTURE and DEATH==73,"clone writer")
    return DECISION


def probe(b):
    # Same volume and budget. A separate tree, never part of a role's selected archive.
    src,dst = b.root/'probe.bin',b.root/'clone.bin'
    data = bytes(range(256))*256
    b.write(src,data)
    with b.operation(META+len(data),META+len(data),len(data)):
        strict_clone(src,b.destination(dst))
        directory_sync(b.root)
        require(checked_bytes(src)==checked_bytes(dst)==data and
                not os.path.samestat(src.stat(),dst.stat()),'same-volume clone')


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


def confirmed(events,sig):
    require([e["event"] for e in events]==["START","PINS"]+["SCHEMA","STRINGS","FORECAST"]*2+
            ["FIT"],"forecast not admitted")
    first=events[0]
    require(events[1]["inputs"]==sig and first["matrix"]==MATRIX and first["metadata"]==SCHEMA
            and first["code"]==CODE==fingerprint(sig) and first["calls"]==0,"forecast binding")
    require(first["limit"]==first["reserve"]==CAP and first["other"]==OTHER,"reserves")
    records=[]
    for j,role in enumerate(ROLES):
        check,strings,record=events[2+j*3:5+j*3]
        require(check==dict(event="SCHEMA",role=role,source=SCHEMA,before=PRINTS[role][0],
                            after=PRINTS[role][1],types=CHANGES[role],totals=EXPECTED,files=548),"schema receipt")
        require(strings["role"]==role and strings["upper"]==BYTES and
                set(strings["fields"])==set(LONG),"stress types")
        for key,(n,count,amount) in strings["fields"].items():
            require(n==776050 and count==LONG[key] and 0<amount<=BYTES[key],"stress length")
        items=record["entries"]
        require(record==dict(event="FORECAST",**plan(role,items),seconds=record["seconds"]) and
                record["seconds"]>0 and GIB<record["reserved"]<=CAP<record["without_clone"] and
                record["files"]==548 and record["rows"]==238173614,"forecast mismatch")
        require(len({t["key"] for t in items})==548 and all(t["clone"] is None or
                0<=t["clone"]<i for i,t in enumerate(items)),"forward clone")
        records.append(record)
    return records


def forecast(pin):
    authorize()
    require(pin==HERE/"forecast01.jsonl" and sha(checked_bytes(pin))==PRIOR,"original envelope")
    return confirmed(list(map(parse_entry,checked_bytes(pin).splitlines())),signature())


def ensure_phase(events,root,role,runner):
    require(role in ROLES and events[0]==dict(event="START",runner=runner,forecast=PRIOR,
            decision=DECISION,limit=CAP,reserve=CAP,additional=OTHER,calls=0),"trial binding")
    expected=["START","FIT","ROOT"]+["LOAD_START","CRASH","RECOVERED"]*ROLES.index(role)+["LOAD_START"]
    require([event["event"] for event in events]==expected and events[2]["path"]==str(root)
            and events[-1]["role"]==role,"worker phase")
    if role==ROLES[1]:
        require(all(e["role"]==ROLES[0] for e in events[3:6]) and events[4]["code"]==73 and
                events[5]["terminal"]["status"]=="INTERRUPTED" and
                events[5]["duplicate_rejected"] is True,"first recovery")


def worker(root,role,pin):
    require(root.resolve()==root and root.parent==TEMP and root.name.startswith("s607-load01-")
            and role in ROLES,"generated workspace only")
    ensure_phase(list(map(parse_entry,checked_bytes(HERE/"crash01.jsonl").splitlines())),
                 root,role,sha(checked_bytes(Path(__file__).resolve())))
    expected=forecast(pin)[ROLES.index(role)]
    changes=[]
    entries,data=produce(role,lambda name,**kw:changes.append(dict(event=name,**kw)))
    previous=list(map(parse_entry,checked_bytes(pin).splitlines()))
    offset=2+3*ROLES.index(role)
    require([parse_entry(encode(x)) for x in changes]==previous[offset:offset+2],"generated schema or strings mismatch")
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
    boot=dict(**identity,status="START",attempt_id="BOOT",name="BOOT",scope="S607_LOAD01")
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
    require(dest.parent==HERE and dest.name=="crash01.jsonl" and pin==HERE/"forecast01.jsonl","proof destination")
    now=time.monotonic()
    runner=sha(checked_bytes(Path(__file__).resolve()))
    with dest.open("xb") as f:
        emit=journal(f)
        emit("START",runner=runner,forecast=PRIOR,decision=DECISION,limit=CAP,reserve=CAP,additional=OTHER,calls=0)
        try:
            expected=forecast(pin)
            emit("FIT",charges=[x["reserved"] for x in expected],under=CAP)
            require(room(TEMP)>=OTHER+3*CAP+3*META,"initial reserve")
            root=Path(tempfile.mkdtemp(dir=TEMP,prefix="s607-load01-"))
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
