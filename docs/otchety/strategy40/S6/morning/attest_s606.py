"""Recompute three approved receipts inside CHECK, leaving every original untouched."""
import json
from pathlib import Path
import sys
from pair_audit_s606 import check,HERE,read,require

COORD=HERE.parents[1]
sys.path.insert(0,str(COORD))
from check_s606 import BATCH,STORAGE,OWN


def attest(name):
    if name=="storage":
        from audit_s606_load import verify
        log=list(map(json.loads,read(COORD/"s606_load_01.jsonl",STORAGE).splitlines()))
        require(log[-1]["event"]=="PASS" and log[-1]["roles"]==verify(),"storage verification")
        return STORAGE
    if name=="pairs":
        from audit_s606 import audit
        log=list(map(json.loads,read(COORD/"s606_01.jsonl",BATCH).splitlines()))
        rows=[]
        audit(lambda event,**kwargs:rows.append(dict(event=event,calls=0,**kwargs)))
        require([{k:v for k,v in x.items() if k!="utc"} for x in log[1:]]==rows,"external witnesses")
        return BATCH
    require(name=="rank","unknown task")
    begin,*rows,end=map(json.loads,read(HERE/"pair_audit01.jsonl",OWN).splitlines())
    require(begin["event"]=="START" and end==dict(event="PASS",calls=0,ids=156,files=3666),"audit")
    require(rows==[dict(event="VERIFIED",calls=0,**item) for item in check()],"contrast audit")
    return OWN


if __name__=="__main__":
    print(attest(sys.argv[1]))
