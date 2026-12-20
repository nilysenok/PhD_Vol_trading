"""Only the signatures in the sealed synthetic receipt. No projection access."""
from publish_s605 import HERE,KEYS,MAX,ROLES,PATHS,checked_bytes,parse_entry,sha,require,versions

PIN="d2c6d8f4caf1fac252e5e6b794d00859e4515f7601f33df3d6d4c21beccaf245"
LABELS=("cash_01","oracle_01","matrix_01")
SIZES=dict(P=4131,S=54,C=144,V=420,sensitivity=301,scores=22,composition=280,drawdown=306,
           loss_counts=324,loss_pairs=306,masks=10944,matched=14,omissions=1824,orientation=448,
           pairs=56,support=948,ticker_year=2142)


def digest(s):
    return len(s)==64 and bytes.fromhex(s).hex()==s


def verify():
    raw=checked_bytes(HERE/"synthetic01.jsonl")
    require(sha(raw)==PIN,"receipt digest")
    stream=iter(map(parse_entry,raw.splitlines()))
    require(next(stream)==dict(event="START",calls=0,code=versions()),"bindings")
    used=total=0
    receipts={}
    for label in LABELS:
        require(next(stream)==dict(event="FIXTURE",label=label),"scenario")
        seals={}
        for role in ROLES:
            e=next(stream)
            require(e==dict(event="ROLE",role=role,signatures=188,calls=0,keys=e["keys"],
                            scope=label,decision="SYNTHETIC") and digest(e["keys"]),"role")
            seals[role]=e["keys"]
            for name in PATHS:
                for event in ("BEGIN","DONE"):
                    require(next(stream)==dict(event=event,name=name),"book order")
            seal=next(stream)
            require(seal["event"]=="SEALED" and seal["role"]==role and seal["calls"]==0 and
                    set(seal["files"])==set(KEYS) and all(map(digest,seal["files"].values())),"table digests")
            used+=seal["used"]
        event=next(stream)
        meta=event["summary"]
        details=event["details"]
        require(event["event"]=="MATCH" and len(meta)==30 and set(details)==set(KEYS) and
                all(meta[k]["rows"]==v for k,v in SIZES.items()) and all(digest(x["sha"]) for x in meta.values()),
                "summary seals")
        require(event["calls"]==event["unstable"]==event["zero"]==0 and
                event["absent"]==(0 if label=="matrix_01" else 301),"signs")
        require(max(x["max_abs"] for x in details.values())<=2e-12
                and all(details[k]["max_abs"]==0 for k in ("F","G","W")),"roles")
        total+=sum(t["bytes"]+4096 for t in meta.values())+262144
        receipts[label]=seals,meta
    require(used<MAX-24*1024**2 and total<24*1024**2 and
            list(stream)==[dict(event="PASS",calls=0,parquet=used,csv=total)],"budget")
    return receipts


if __name__=="__main__":
    for name,(_,items) in verify().items():
        print(name,sum(x["rows"] for x in items.values()),len(items))
    print(PIN)
