"""Fresh generated CHECK. Grants no R access, revalidates all generated publications."""
import re
from pathlib import Path
import subprocess
import sys
import time
from trial_s605 import trial
from execute_s605 import (HERE,TEMP,COORD,ROLES,checked_bytes,sha,packed,require,parse_entry,
                        signed,receipt,check_tree,journal,DIAP)
from envelope import KRUGI,PROJECT
from c104_provenance import source_closure
from bridge import context as predecessor,REF_TABLES,KEYS
from acceptance import verify_proof
from quota_s605_02 import authorize,PRIOR
from wave_s605 import pins
from count_s605 import COUNT,counts,LINE,LINK

PARENT=HERE.parent
PRE=PARENT/"preflight"
LEGACY="11d3257e96de1b1ad78438f28cb04b6779a0a02ad65638e7af9ec5b2227944c3"
LOAD="441afdf54adab7697c2d79b1ae5cd2c0e5e656271c28c09ed3138827294c4eb1"
KINDS=("cash","positive")
TESTS=sorted(HERE.glob("test*_s605.py"))
SCRIPTS=[("unit",["-m","pytest","-q","-p","no:cacheprovider",*map(str,TESTS)]),
         ("pairs",[str(COORD/"audit_s605.py")]),("storage",[str(COORD/"audit_s605_load.py")]),
         ("rank",[str(HERE/"pair_audit_s605.py")])]


def context():
    version=predecessor()
    seeds=sorted(PARENT.glob("*01.py"))+sorted(HERE.glob("*.py"))
    seeds+=[HERE/k for k in ("ENTRY.md","TRIALS.md","MATRIX.md","DECISION.md","LIMITS.md",
            "RETRY.md","PLACEMENT.md","forecast01.jsonl","crash01.jsonl","prefix01.jsonl","crash02.jsonl")]
    seeds+=[PARENT/k for k in ("CARD05.md","POWER05.md","BASIS01.md","CONDITIONAL01.md","SCREEN01.md",
                              "PLAN.csv","DESIGN.md","ANALYSIS.md","RESULTS.csv","study05/METHOD.md")]
    seeds+=[COORD/k for k in ("S605_REVIEW.md","S5/peer605/REVIEW.md","audit_s605.py","audit_s605_load.py",
                             "audit_s605_plan.py","audit_s605_stop.py","audit_s605_weights.py","audit_c131.py",
                             "S6_BUDGET05.md","S6_BUDGET05_02.md","S604_COUNT_01.json","S505_COUNT_01.json",
                             "R_INPUTS.md","R_RESTORE.md")]
    seeds+= [KRUGI/(k+".py") for k in ("revision_stats_author","revision_stats_check","c118_summary",
             "c116_orders","c116_independent_execution","c118_pipeline","c118_independent_pipeline")]
    files=source_closure(seeds,[HERE,PARENT,COORD,PRE,KRUGI,DIAP/"scripts/diap"])
    require(sha(checked_bytes(PRE/"check02.jsonl"))==LEGACY,"C131 proof")
    require(sha(checked_bytes(HERE/"forecast01.jsonl"))==PRIOR,"load forecast")
    require(sha(checked_bytes(HERE/"crash02.jsonl"))==LOAD,"load proof")
    require(sha(checked_bytes(COORD/"S505_COUNT_01.json"))==COUNT,"D-199")
    counts(LINE+b"\n"+LINK)
    return dict(predecessor=sha(packed(version)),files={str(p):sha(checked_bytes(p)) for p in files},
                units=pins(),approval=authorize(),legacy=LEGACY,forecast=PRIOR,load=LOAD,base=COUNT)


def number(proof):
    m=re.fullmatch(r"check_s605_([0-9]{2})[.]jsonl",proof.name)
    require(proof.parent==HERE and m and int(m[1])>=1,"proof location")
    return m[1]


def verify_trial(kind,attempt,freeze,pin):
    prefix="S605_test_"+kind+"_"+attempt
    rows=list(map(parse_entry,signed(TEMP/(prefix+".jsonl"),pin).splitlines()))
    require([e["event"] for e in rows]==["START","ROLE","SEALED","ROLE","SEALED",
            "VERIFIED","VERIFIED","REFERENCE","REFERENCE","MATCH","PASS"],"trial order")
    require(rows[0]==dict(event="START",history=0,kind=kind,context=freeze),"trial origin")
    inodes=set()
    ids=set()
    for i,role in enumerate(ROLES):
        loc,sealed=rows[1+i*2:3+i*2]
        out=TEMP/(prefix+"_"+role)
        grant=dict(synthetic=True,context=freeze,role=role,kind=kind)
        digest,item,starts=receipt(out,role,kind,grant)
        verified=rows[5+i]
        require(loc==dict(event="ROLE",role=role,out=str(out)) and
                sealed==dict(event="SEALED",role=role,pin=digest,files=448,count=19) and
                verified==dict(event="VERIFIED",role=role,pin=digest,files=448,charged=item["charged"]),
                "trial binding")
        paths=check_tree(out/role,item["inventory"])
        require(not ids.intersection(starts) and not inodes.intersection(paths),"overlap")
        ids.update(starts)
        inodes.update(paths)
        ref=rows[7+i]
        require(ref["role"]==role and ref["synthetic_originals"] is True and ref["tables"]==13 and
                set(ref["witness"])==set(REF_TABLES+["c105_"+k for k in KEYS]) and
                all(re.fullmatch("[a-f0-9]{64}",v) for v in ref["witness"].values()) and
                ref["max_abs"]==0 and ref["orders"]==ref["filled"]==(238 if kind=="positive" else 0),"REF")
    r=rows[9]["report"]
    require((r["tables"],r["views"],r["positions"])==(387,22,374) and r["max_abs"]<=1.e-10,"tables")
    require(set(rows[9]["decision"])=={"A","B","C"} and all(len(g["money"])==dict(A=32,B=26,C=42)[k] and len(g["primary"])==5
            and len(g["target"])==4 for k,g in rows[9]["decision"].items()),"decisions")
    require(len(inodes)==896 and len(ids)==38 and len(r["long"])==18 and r["insufficient"]==
            sum(len(v["insufficient"]) for v in rows[9]["decision"].values()),"group summary")
    return dict(kind=kind,sha=pin,report=r,files=len(inodes),starts=len(ids))


def verify(proof):
    attempt=number(proof)
    raw=checked_bytes(proof)
    events=list(map(parse_entry,raw.splitlines()))
    require([e["event"] for e in events]==["START"]+["TESTS"]*len(SCRIPTS)+["PAIR","PAIR","PASS"],"proof events")
    frozen=context()
    begin=events[0]
    digest=sha(packed(frozen))
    require(begin["freeze"]==frozen and begin["history"]==0 and events[-1]["context"]==digest,"stale code")
    verify_proof(PRE/"check02.jsonl")
    for row,(name,args) in zip(events[1:5],SCRIPTS):
        require(row["name"]==name and row["command"]==[sys.executable,"-B",*args] and
                row["exit"]==0 and sha(row["log"].encode())==row["sha"],"tests")
        log=row["log"]
        if name=="unit":
            require(re.search(r"\b206 passed",log) and "failed" not in log,"unit tests")
        if name=="storage":
            record=parse_entry(log.encode())
            for role,left in zip(ROLES,(1686020096,1585000448)):
                report=record[role]
                require(report["status"]=="INTERRUPTED" and report["rows"]==182113555 and
                        report["files"]==397 and report["measurements"]==1212 and report["remaining"]==left
                        and report["charged"]==3*1024**3-left,"sealed storage")
        if name in ("pairs","rank"):
            modes=("cash","oracle","matrix") if name=="pairs" else ("cash_01","oracle_01","matrix_01")
            vals=(1123118,1123308,7636080) if name=="pairs" else (0,17,24442)
            require(len(log.splitlines())==3 and
                    all(line.startswith(f"{k} {v} ") for line,k,v in zip(log.splitlines(),modes,vals)),
                    "generated trials")
    for kind,row in zip(KINDS,events[5:7]):
        require(row==dict(event="PAIR",**verify_trial(kind,attempt,digest,row["sha"])),"pair")
    require(checked_bytes(proof)==raw,"proof change")
    return sha(raw)


def run(proof):
    attempt=number(proof)
    start=time.monotonic()
    with proof.open("xb") as f:
        emit=journal(f)
        frozen=context()
        digest=sha(packed(frozen))
        emit("START",freeze=frozen,history=0)
        try:
            verify_proof(PRE/"check02.jsonl")
            for name,args in SCRIPTS:
                cmd=[sys.executable,"-B",*args]
                proc=subprocess.run(cmd,cwd=PROJECT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                    text=True,timeout=900)
                emit("TESTS",name=name,exit=proc.returncode,command=cmd,log=proc.stdout,sha=sha(proc.stdout.encode()))
                require(proc.returncode==0,name+" "+proc.stdout[-700:])
            for k in KINDS:
                path,pin=trial(k,attempt,digest)
                emit("PAIR",**verify_trial(k,attempt,digest,pin))
            require(frozen==context(),"source drift")
            emit("PASS",context=digest,elapsed=time.monotonic()-start)
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise
    print(verify(proof))


if __name__=="__main__":
    run(Path(sys.argv[1]).absolute())
