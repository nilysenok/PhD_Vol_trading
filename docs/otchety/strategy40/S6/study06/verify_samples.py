"""Only the signatures in the sealed synthetic receipt. No projection access."""
from publish_s606 import HERE,KEYS,MAX,ROLES,PATHS,checked_bytes,parse_entry,sha,require,versions

PIN="23c1f81ea3884a9d4214d94416adad5681f3563b04340b0e325acd2e3a6656d6"
LABELS=("cash_01","oracle_01","matrix_01")
SIZES=dict(P=8100,O=900,S=75,C=200,V=645,sensitivity=516,scores=29,composition=430,drawdown=425,
           loss_counts=450,loss_pairs=425,masks=17856,matched=24,omissions=2976,means=144,
           pairs=86,support=290,ticker_year=2975,tests=202,amounts=300,evening=36,reservation=75)

def digest(s):
    return len(s)==64 and bytes.fromhex(s).hex()==s


def verify():
    raw=checked_bytes(HERE/"synthetic01.jsonl")
    require(sha(raw)==PIN,"receipt digest")
    stream=iter(map(parse_entry,raw.splitlines()))
    require(next(stream)==dict(event="START",calls=0,code=versions()),"bindings")
    total=0
    used=dict.fromkeys(ROLES,0)
    receipts={}
    for label in LABELS:
        require(next(stream)==dict(event="FIXTURE",label=label),"scenario")
        seals={}
        for role in ROLES:
            e=next(stream)
            require(e==dict(event="ROLE",role=role,signatures=283,calls=0,keys=e["keys"],
                            scope=label,decision="SYNTHETIC") and digest(e["keys"]),"role")
            seals[role]=e["keys"]
            for name in PATHS:
                for event in ("BEGIN","DONE"):
                    require(next(stream)==dict(event=event,name=name),"book order")
            seal=next(stream)
            require(seal["event"]=="SEALED" and seal["role"]==role and seal["calls"]==0 and
                    set(seal["files"])==set(KEYS) and all(map(digest,seal["files"].values())),"table digests")
            used[role]+=seal["used"]
        event=next(stream)
        meta=event["summary"]
        details=event["details"]
        require(event["event"]=="MATCH" and len(meta)==39 and set(details)==set(KEYS) and
                all(meta[k]["rows"]==v for k,v in SIZES.items()) and all(digest(x["sha"]) for x in meta.values()),
                "summary seals")
        require(event["calls"]==event["unstable"]==event["zero"]==0 and
                event["absent"]==(0 if label=="matrix_01" else 516),"signs")
        require(max(x["max_abs"] for x in details.values())<=2e-12
                and all(details[k]["max_abs"]==0 for k in ("F","G","W","I")),"roles")
        total+=sum(t["bytes"]+4096 for t in meta.values())+262144
        receipts[label]=seals,meta
    require(max(used.values())<MAX-24*1024**2 and total<24*1024**2 and
            list(stream)==[dict(event="PASS",calls=0,parquet=used,csv=total)],"budget")
    return receipts


if __name__=="__main__":
    for name,(_,items) in verify().items():
        print(name,sum(x["rows"] for x in items.values()),len(items))
    print(PIN)
