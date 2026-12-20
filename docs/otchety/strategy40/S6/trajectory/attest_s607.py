"""Recompute approved signed checks inside the synthetic CHECK, generating no books."""
import json
from math import isfinite
import sys
from pair_audit_s607 import HERE,CASES,METHOD,ROLES,source,audit,sha,read,require

COORD=HERE.parents[1]
sys.path.insert(0,str(COORD))
from check_s607 import BATCH,PLAN,STORAGE,OWN,CODE,PRIOR,LOAD


def same_clock(current,previous):
    expected={"bars","kept","paths","decisions"}
    metrics={"index","full","sparse"}
    require(set(previous)==set(current)==expected|metrics,"timing shape")
    require(all(type(r[k]) is float and isfinite(r[k]) and r[k]>0 for r in (current,previous) for k in metrics),
            "timing value")
    require(all(type(r[k]) is int and r[k]>=0 for r in (current,previous) for k in expected)
            and all(current[k]==previous[k] for k in expected) and current["paths"]==24 and
            current["bars"]>=current["kept"],"decision inventory")


def quantitative():
    begin,*rows,end=map(json.loads,read(HERE/"pair_audit01.jsonl",OWN).splitlines())
    require(begin["event"]=="START" and begin["method"]==METHOD and begin["calls"]==0 and
            begin["script"]==sha((HERE/"pair_audit_s607.py").read_bytes()) and
            end==dict(event="PASS",calls=0,ids=156,files=3666),"audit")
    require(tuple(r["case"] for r in rows)==CASES and set(begin["waves"])==set(CASES),"synthetic identity")
    seen=set()
    ids=set()
    for rec in rows:
        case=rec["case"]
        timing=rec.pop("decisions")
        require(set(timing)==set(ROLES),"timing roles")
        for role,base,pins,paths,info in source(case,begin["waves"][case],seen,ids):
            values,measured=audit(base,pins,paths,info,case)
            same_clock(measured,timing[role])
            require(rec==dict(event="VERIFIED",calls=0,case=case,**values),"content")
    require(len(seen)==3666 and len(ids)==156,"coverage")
    return OWN


def check_start(name,row):
    script={"plan":"audit_s607_plan.py","storage":"audit_s607_load.py","pairs":"audit_s607.py"}[name]
    require(row.get("event")=="START" and type(row.get("calls")) is int and row["calls"]==0,"audit start")
    source=row.get("code")
    if name!="plan":
        require(type(source) is dict,"code manifest")
        source=source.get(script)
    require(source==CODE[script],"audit program")
    if name=="storage":
        require(row.get("plan")==PLAN and row.get("forecast")==PRIOR and row.get("source")==LOAD,
                "load lineage")


def attest(name):
    if name=="rank":
        return quantitative()
    if name=="storage":
        from audit_s607_load import verify
        log=list(map(json.loads,read(COORD/"s607_load_01.jsonl",STORAGE).splitlines()))
        check_start(name,log[0])
        require(log[-1]["event"]=="PASS" and log[-1]["calls"]==0 and log[-1]["roles"]==verify(),"storage verification")
        return STORAGE
    if name=="pairs":
        from audit_s607 import audit as inspect
        path,h="s607_01.jsonl",BATCH
    else:
        require(name=="plan","only registered checks")
        from audit_s607_plan import audit as inspect
        path,h="s607_plan_01.jsonl",PLAN
    log=list(map(json.loads,read(COORD/path,h).splitlines()))
    check_start(name,log[0])
    rows=[]
    def record(event,**items):
        require(items.get("calls",0)==0 and "event" not in items,"audit identity")
        rows.append(dict({"event":event,"calls":0},**items))
    inspect(record)
    if name=="plan":
        rows.append(dict(event="PASS",calls=0,verified=1096))
    expected=["MATCH"]*3 if name=="pairs" else ["ROLE"]*2
    require([r["event"] for r in log]==["START",*expected,"PASS"],"audit sequence")
    require([{k:v for k,v in x.items() if k!="utc"} for x in log[1:]]==json.loads(json.dumps(rows,allow_nan=False)),
            "external witnesses")
    return h


if __name__=="__main__":
    print(attest(sys.argv[1]))
