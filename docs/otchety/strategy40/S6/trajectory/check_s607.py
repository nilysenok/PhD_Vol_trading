"""Fresh generated CHECK. Grants no R access, revalidates all generated publications."""
import re
from pathlib import Path
import subprocess
import sys
import time
from trial_s607 import trial
from execute_s607 import (HERE,TEMP,COORD,ROLES,checked_bytes,sha,packed,require,parse_entry,
                        signed,receipt,check_tree,journal,DIAP)
from envelope import KRUGI,PROJECT
from c104_provenance import source_closure
from bridge import context as predecessor,REF_TABLES,KEYS
from acceptance import verify_proof
from quota_s607 import authorize,PRIOR
from wave_s607 import pins
from count_s607 import PREVIOUS,previous as prior_ids

PARENT=HERE.parent
PRE=PARENT/"preflight"
LEGACY="11d3257e96de1b1ad78438f28cb04b6779a0a02ad65638e7af9ec5b2227944c3"
LOAD="6828b82d13c043e83e7d759c98082477498c5637a948a46416ffad3037ff1486"
KINDS=("cash","positive")
TESTS=sorted(HERE.glob("test*.py"))
BATCH="5663a5f546f88cceaff2568a885851ae882a562994bbd0dee1fbafdf310278b5"
STORAGE="b0f91c2c7ea46252242b6b132025a04fa5fee6e4bca3de7bcd79e53338ec7036"
PLAN="2dbb89d86842d46d8a874b90aa1e06c603a89fe5ceb29e7252ad09107ce47c69"
OWN="f7356f3c644d8a5549da0f3133c28298c9b156f8d40f79baa330f92031caac86"
CODE={"audit_s607.py":"274cd1cb5987a9f96505411bd64e4d00fb05a8699ee6eb7546a062eb736f8888",
      "audit_s607_plan.py":"73d763d199be78a3aa48d0a640655c24081a1aee6ef817e466fbea1b3a9c95ea",
      "audit_s607_load.py":"2a6ce59d69cb66a2556c2579ad1216a8f8ba712dab7a0dbe0821ca65eddcf1f0"}
SCRIPTS=[("unit",["-m","pytest","-q","-p","no:cacheprovider",*map(str,TESTS)])]
SCRIPTS += [(name,[str(HERE/"attest_s607.py"),name]) for name in ("pairs","plan","storage","rank")]


def context():
    version=predecessor()
    seeds=sorted(PARENT.glob("*01.py"))+sorted(HERE.glob("*.py"))
    seeds+=[HERE/k for k in ("ENTRY.md","TRIALS.md","LIMITS.md","COUNTS.md","METHOD.md","STORAGE.md",
            "forecast01.jsonl","schemas01.jsonl","crash01.jsonl","pair_audit01.jsonl")]
    seeds+=[PARENT/k for k in ("CARD07.md","POWER07.md","DECISION07.md","CONTRAST07.md","BOUNDS07.md","BASIS01.md",
                              "CONDITIONAL01.md","SCREEN01.md","conflict/meter_s605.py","PLAN.csv","DESIGN.md",
                              "ANALYSIS.md","RESULTS.csv","study07/METHOD.md")]
    seeds+=[COORD/k for k in ("S607_REVIEW.md","S5/peer607/REVIEW.md","audit_s607.py","audit_s607_load.py",
                             "audit_s607_plan.py","s607_01.jsonl","s607_load_01.jsonl","s607_plan_01.jsonl","audit_c131.py",
                             "S6_BUDGET07.md","S606_COUNT_01.json","R_INPUTS.md","R_RESTORE.md")]
    seeds+= [KRUGI/(k+".py") for k in ("revision_stats_author","revision_stats_check","c118_summary",
             "c116_orders","c116_independent_execution","c118_pipeline","c118_independent_pipeline")]
    files=source_closure(seeds,[HERE,PARENT,PARENT/"morning",PARENT/"conflict",PARENT/"rotation",
                                PARENT/"bounce",COORD,PRE,KRUGI,DIAP/"scripts/diap"])
    require(sha(checked_bytes(PRE/"check02.jsonl"))==LEGACY,"C131 proof")
    require(sha(checked_bytes(HERE/"forecast01.jsonl"))==PRIOR,"load forecast")
    require(sha(checked_bytes(HERE/"crash01.jsonl"))==LOAD,"load proof")
    require(all(sha(checked_bytes(COORD/n))==h for n,h in CODE.items()),"external checks")
    require(sha(checked_bytes(PARENT/"study07/METHOD.md"))==
            "60eab7aa75a0edbdddea751b6658dbbf1c20d12bd97c6a16065da6ac6927aff2","method")
    require(sha(checked_bytes(COORD/"S606_COUNT_01.json"))==PREVIOUS,"baseline hash")
    require(sha(checked_bytes(COORD/"s607_01.jsonl"))==BATCH and
            sha(checked_bytes(COORD/"s607_load_01.jsonl"))==STORAGE and
            sha(checked_bytes(COORD/"s607_plan_01.jsonl"))==PLAN and
            sha(checked_bytes(HERE/"pair_audit01.jsonl"))==OWN,"audit pins")
    return dict(predecessor=sha(packed(version)),files={str(p):sha(checked_bytes(p)) for p in files},
                units=pins(),approval=authorize(),legacy=LEGACY,forecast=PRIOR,load=LOAD,base=PREVIOUS)


def number(proof):
    m=re.fullmatch(r"check_s607_([0-9]{2})[.]jsonl",proof.name)
    require(proof.parent==HERE and m and int(m[1])>=1,"proof location")
    return m[1]


def verify_trial(kind,attempt,freeze,pin):
    prefix="S607_test_"+kind+"_"+attempt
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
                sealed==dict(event="SEALED",role=role,pin=digest,files=613,count=26) and
                verified==dict(event="VERIFIED",role=role,pin=digest,files=613,charged=item["charged"]),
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
    require((r["tables"],r["views"],r["positions"])==(538,29,493) and r["max_abs"]<=1.e-10,"tables")
    require(set(rows[9]["decision"])=={"A","B","C"} and all(len(g["money"])==dict(A=78,B=62,C=62)[k]
            and set(g["books"])=={k,"E_"+k}
            and all(len(x["primary"])==5 and len(x["target"])==4 for x in g["books"].values())
            for k,g in rows[9]["decision"].items()),"decisions")
    require(len(inodes)==1226 and len(ids)==52 and len(r["long"])==25 and r["insufficient"]==
            sum(len(v["insufficient"]) for v in rows[9]["decision"].values()),"group summary")
    require(r["opportunities"]==31042 and 0<=r["insufficient"]<=242,"power counts")
    for axis in ("net","move"):
        summary=r[axis]
        require(0<=summary["absent"]<=24 and summary["absent"]<=summary["empty"]<=516
                and 0<=summary["unstable"]<=516-summary["empty"],"D counts")
    require(all(r["move"][k]==r["net"][k] for k in ("empty","absent")),"D support")
    return dict(kind=kind,sha=pin,report=r,files=len(inodes),starts=len(ids),ids=sorted(ids))


def verify(proof):
    attempt=number(proof)
    raw=checked_bytes(proof)
    events=list(map(parse_entry,raw.splitlines()))
    require([e["event"] for e in events]==["START"]+["TESTS"]*len(SCRIPTS)+["PAIR","PAIR","PASS"],"proof events")
    frozen=context()
    begin=events[0]
    digest=sha(packed(frozen))
    require(begin["freeze"]==frozen and begin["history"]==0 and events[-1]["context"]==digest,"stale code")
    prior_ids(checked_bytes(COORD/"S606_COUNT_01.json"))
    verify_proof(PRE/"check02.jsonl")
    after=1+len(SCRIPTS)
    for row,(name,args) in zip(events[1:after],SCRIPTS):
        require(row["name"]==name and row["command"]==[sys.executable,"-B",*args] and
                row["exit"]==0 and sha(row["log"].encode())==row["sha"],"tests")
        log=row["log"]
        if name=="unit":
            require(re.search(r"\b502 passed",log) and "failed" not in log,"unit tests")
        else:
            require(log.strip()==dict(pairs=BATCH,plan=PLAN,storage=STORAGE,rank=OWN)[name],"attestation")
    for kind,row in zip(KINDS,events[after:after+2]):
        require(row==dict(event="PAIR",**verify_trial(kind,attempt,digest,row["sha"])),"pair")
    require(len(set(events[after]["ids"]+events[after+1]["ids"]))==104,"duplicate trial id")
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
            prior_ids(checked_bytes(COORD/"S606_COUNT_01.json"))
            verify_proof(PRE/"check02.jsonl")
            for name,args in SCRIPTS:
                cmd=[sys.executable,"-B",*args]
                proc=subprocess.run(cmd,cwd=PROJECT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                    text=True,timeout=900)
                emit("TESTS",name=name,exit=proc.returncode,command=cmd,log=proc.stdout,sha=sha(proc.stdout.encode()))
                require(proc.returncode==0,name+" "+proc.stdout[-700:])
                if name=="unit":
                    require(re.search(r"\b502 passed",proc.stdout) and "failed" not in proc.stdout,"unit tests")
                else:
                    require(proc.stdout.strip()==dict(pairs=BATCH,plan=PLAN,storage=STORAGE,rank=OWN)[name],"receipt")
            previous=set()
            for k in KINDS:
                path,pin=trial(k,attempt,digest)
                summary=verify_trial(k,attempt,digest,pin)
                require(not previous.intersection(summary["ids"]),"attempt collision")
                previous.update(summary["ids"])
                emit("PAIR",**summary)
            require(frozen==context(),"source drift")
            emit("PASS",context=digest,elapsed=time.monotonic()-start)
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise
    print(verify(proof))


if __name__=="__main__":
    run(Path(sys.argv[1]).absolute())
