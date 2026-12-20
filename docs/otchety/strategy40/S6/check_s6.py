"""Fresh generated CHECK. Grants no R access, revalidates all generated publications."""
import re
from pathlib import Path
import subprocess
import sys
import time
from trial_s6 import trial
from execute_s6 import (HERE,TEMP,COORD,ROLES,checked_bytes,sha,packed,require,parse_entry,
                        signed,receipt,check_tree,journal,DIAP)
from envelope import KRUGI,PROJECT
from c104_provenance import source_closure
from bridge import context as predecessor,REF_TABLES,KEYS
from acceptance import verify_proof
from quota_s6 import authorize,PRIOR
from wave01 import pins

PRE=HERE/"preflight"
LEGACY="11d3257e96de1b1ad78438f28cb04b6779a0a02ad65638e7af9ec5b2227944c3"
LOAD="22fbd1145229387bb5c8f624c1333c20928750bdac13068c14f73fbc258a201a"
COUNT="ee5620565b495029fc4e39d7521cdfdd1965ae73266e29c9611f04dd8d00cb62"
KINDS=("cash","positive")
LOCAL=["admission","execute","trial","check","session","gates","load","quota","test_gates","test_admission"]
TESTS=sorted(HERE.glob("test*01.py"))+[HERE/f"test_{name}_s6.py" for name in ("gates","admission")]


def context():
    version=predecessor()
    seeds=sorted(HERE.glob("*01.py"))+[HERE/(k+"_s6.py") for k in LOCAL]
    seeds+= [HERE/k for k in ("ENTRY_S601.md","WAVE01.md","LOAD01.md","BASIS01.md","SCREEN_RESULT01.md",
             "ROADMAP01.md","REVISION131.md","PLAN.csv","REVIEW01.md","DESIGN.md","ANALYSIS.md")]
    seeds+= [COORD/k for k in ("S6_STORAGE_REVIEW.md","audit_s601.py","audit_c131.py","S6_BUDGET01.md")]
    seeds+= [KRUGI/(k+".py") for k in ("revision_stats_author","revision_stats_check","c118_summary",
             "c116_orders","c116_independent_execution","c118_pipeline","c118_independent_pipeline")]
    files=source_closure(seeds,[HERE,PRE,KRUGI,DIAP/"scripts/diap"])
    require(sha(checked_bytes(PRE/"check02.jsonl"))==LEGACY,"C131 proof")
    require(sha(checked_bytes(HERE/"forecast01.jsonl"))==PRIOR,"load forecast")
    require(sha(checked_bytes(HERE/"crash02.jsonl"))==LOAD,"load proof")
    require(sha(checked_bytes(COORD/"S5CTRL_COUNT_01.json"))==COUNT,"D-199")
    return dict(predecessor=sha(packed(version)),files={str(p):sha(checked_bytes(p)) for p in files},
                units=pins(),approval=authorize(),legacy=LEGACY,forecast=PRIOR,load=LOAD,base=COUNT)


def number(proof):
    m=re.fullmatch(r"check_s601_([0-9]{2})[.]jsonl",proof.name)
    require(proof.parent==HERE and m and int(m[1])>=2,"proof location")
    return m[1]


def verify_trial(kind,attempt,freeze,pin):
    prefix="S601_test_"+kind+"_"+attempt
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
                sealed==dict(event="SEALED",role=role,pin=digest,files=275,count=9) and
                verified==dict(event="VERIFIED",role=role,pin=digest,files=275,charged=item["charged"]),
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
    require((r["tables"],r["views"],r["positions"])==(234,12,204) and r["max_abs"]<=1.e-10,"tables")
    require(set(rows[9]["decision"])==set("ABC") and all(len(g["money"])==12 and len(g["primary"])==5
            and len(g["target"])==4 for g in rows[9]["decision"].values()),"decisions")
    return dict(kind=kind,sha=pin,report=r,files=len(inodes),starts=len(ids))


def verify(proof):
    attempt=number(proof)
    raw=checked_bytes(proof)
    events=list(map(parse_entry,raw.splitlines()))
    require([e["event"] for e in events]==["START","TESTS","TESTS","PAIR","PAIR","PASS"],"proof events")
    frozen=context()
    begin=events[0]
    digest=sha(packed(frozen))
    require(begin["freeze"]==frozen and begin["history"]==0 and events[-1]["context"]==digest,"stale code")
    verify_proof(PRE/"check02.jsonl")
    for row,name in zip(events[1:3],("unit","storage")):
        require(row["name"]==name and row["exit"]==0 and sha(row["log"].encode())==row["sha"],"tests")
        if name=="unit":
            require(re.search(r"\b134 passed",row["log"]) and "failed" not in row["log"],"unit tests")
        else:
            require(row["log"].count("PASS")==5 and row["log"].count("INTERRUPTED")==2,"storage audit")
    for kind,row in zip(KINDS,events[3:5]):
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
            for name,args in [("unit",["-m","pytest","-q","-p","no:cacheprovider",*map(str,TESTS)]),
                              ("storage",[str(COORD/"audit_s601.py")])]:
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
