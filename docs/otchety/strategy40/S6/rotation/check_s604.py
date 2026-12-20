"""Fresh generated CHECK. Grants no R access, revalidates all generated publications."""
import re
from pathlib import Path
import subprocess
import sys
import time
from trial_s604 import trial
from execute_s604 import (HERE,TEMP,COORD,ROLES,checked_bytes,sha,packed,require,parse_entry,
                        signed,receipt,check_tree,journal,DIAP)
from envelope import KRUGI,PROJECT
from c104_provenance import source_closure
from bridge import context as predecessor,REF_TABLES,KEYS
from acceptance import verify_proof
from quota_s604 import authorize,PRIOR
from wave_s604 import pins

PARENT=HERE.parent
PRE=PARENT/"preflight"
LEGACY="11d3257e96de1b1ad78438f28cb04b6779a0a02ad65638e7af9ec5b2227944c3"
LOAD="42248caf1e50a7feb2e3155cd2f995dd21d61baeef6e284afddfaa0547b7672c"
COUNT="d6d458a1920681301d7edaa3564e6c63a7ee003215f7472199021816f0e025e2"
KINDS=("cash","positive")
LOCAL="admission execute trial check session gates load quota count events coverage matched effects fixture binary fractions calendar stream test_gates test_admission".split()
TESTS=sorted(HERE.glob("test*_s604.py"))
SCRIPTS=[("unit",["-m","pytest","-q","-p","no:cacheprovider",*map(str,TESTS)]),
         ("pairs",[str(COORD/"audit_s604.py")]),("storage",[str(COORD/"audit_s604_load.py")]),
         ("rank",[str(HERE/"pair_audit_s604.py")])]


def context():
    version=predecessor()
    seeds=sorted(PARENT.glob("*01.py"))+[HERE/(k+"_s604.py") for k in LOCAL]+TESTS
    seeds+=[HERE/k for k in ("ENTRY.md","TIME.md","TRIALS.md","MATRIX.md","DECISION.md","LIMITS.md",
            "matched_s604.py","conftest.py","pair_audit_s604.py")]
    seeds+=[PARENT/k for k in ("CARD04.md","POWER04.md","REVISION03.md","TRIPLE02.md","bounce/matched_s603.py",
                              "study03/REPORT.md","study03/REVISION.md","study03/VERIFY.md","BASIS01.md","CONDITIONAL01.md","SCREEN01.md",
                              "REVISION131.md","REVISION02.md","study02/REPORT.md","study02/VERIFY.md","study02/REVISION.md","PLAN.csv","DESIGN.md","ANALYSIS.md","RESULTS.csv",
                              "study/REVISION.md","study/REPORT.md","study/VERIFY.md","study/METHOD.md")]
    seeds+=[COORD/k for k in ("S604_REVIEW.md","S604_STORAGE_REVIEW.md","S5/peer04/REVIEW.md","audit_s604.py","audit_s604_load.py","audit_s604_plan.py","audit_c131.py",
                             "S6_BUDGET04.md","S503_COUNT_01.json","R_INPUTS.md","R_RESTORE.md")]
    seeds+= [KRUGI/(k+".py") for k in ("revision_stats_author","revision_stats_check","c118_summary",
             "c116_orders","c116_independent_execution","c118_pipeline","c118_independent_pipeline")]
    files=source_closure(seeds,[HERE,PARENT,COORD,PRE,KRUGI,DIAP/"scripts/diap"])
    require(sha(checked_bytes(PRE/"check02.jsonl"))==LEGACY,"C131 proof")
    require(sha(checked_bytes(HERE/"forecast01.jsonl"))==PRIOR,"load forecast")
    require(sha(checked_bytes(HERE/"crash01.jsonl"))==LOAD,"load proof")
    require(sha(checked_bytes(COORD/"S503_COUNT_01.json"))==COUNT,"D-199")
    return dict(predecessor=sha(packed(version)),files={str(p):sha(checked_bytes(p)) for p in files},
                units=pins(),approval=authorize(),legacy=LEGACY,forecast=PRIOR,load=LOAD,base=COUNT)


def number(proof):
    m=re.fullmatch(r"check_s604_([0-9]{2})[.]jsonl",proof.name)
    require(proof.parent==HERE and m and int(m[1])>=1,"proof location")
    return m[1]


def verify_trial(kind,attempt,freeze,pin):
    prefix="S604_test_"+kind+"_"+attempt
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
                sealed==dict(event="SEALED",role=role,pin=digest,files=486,count=20) and
                verified==dict(event="VERIFIED",role=role,pin=digest,files=486,charged=item["charged"]),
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
    require((r["tables"],r["views"],r["positions"])==(423,23,391) and r["max_abs"]<=1.e-10,"tables")
    require(set(rows[9]["decision"])=={"A","B","C"} and
            all(len(g["money"])==(58 if k=="B" else 52) and set(g["books"])=={k,"E_"+k}
                and all(len(m["primary"])==5 and len(m["target"])==4 for m in g["books"].values())
                for k,g in rows[9]["decision"].items()),"decisions")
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
            require(re.search(r"\b179 passed",log) and "failed" not in log,"unit tests")
        if name=="storage":
            record=parse_entry(log.encode())
            for role,left in zip(ROLES,(634068992,529186816)):
                require(record[role]==dict(status="INTERRUPTED",rows=190573806,files=433,
                        remaining=left,charged=2**31-left),"sealed storage")
        if name in ("pairs","rank"):
            lines=log.splitlines()
            if name=="pairs":
                expected=[("cash",1171713),("oracle",1171912),("matrix",4493503)]
                require(len(lines)==3 and lines[-1].endswith(" 22 2 289"),"generated times")
            else:
                require(len(lines)==9 and lines[6].startswith("author 22 ") and
                        lines[7].startswith("independent 22 "),"audit times")
                lines=lines[2::3]
                expected=[("cash_01",0),("oracle_01",17),("matrix_01",13325)]
            require(all(line.startswith(f"{k} {v} ") for line,(k,v) in zip(lines,expected)),"generated trials")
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
