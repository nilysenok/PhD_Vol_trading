"""Audit the S6-07 receipts only. Accept no synthetic projections or aggregate bodies."""
import math
from publish_s607 import HERE,KEYS,MAX,ROLES,PATHS,checked_bytes,parse_entry,sha,require,versions,pack
from measure_s607 import WAVES

BINDING="19eaf13aebb02df191ca55031c6396e0b32aec6cbbb2e258b49dd00f31bc432b"
LABELS=("cash_01","oracle_01","matrix_01")
SIZES=dict(P=8100,O=900,S=75,C=200,V=615,sensitivity=1032,scores=29,composition=410,
           loss_counts=450,loss_pairs=425,masks=14400,matched=24,omissions=2400,means=144,
           pairs=82,support=242,ticker_year=2975,tests=202,amounts=300,evening=36,reservation=75,
           lists=123,effects=1599,ranked=75,scaled=123,joint=900,trimmed=225,distribution=864,
           entry_bridge=36,substitution=252,threshold=72,price=864,funnel=548,events=4464)
VARIABLE=("drawdown hours trades quantiles days ticker_quarter clock state time execution "
          "boundaries strata highs sales calendar morning replacement").split()
ALL=set(VARIABLE)|set(SIZES)


def digest(s):
    return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)


def expected(label):
    pos,neg,missing=(290,226,0) if label=="matrix_01" else (0,0,516)
    return {k:dict(plus=pos,minus=neg,zero=0,absent=missing,unstable=0) for k in ("net","move")}


def count(n):
    return type(n) is int and n>=0


def sequence(records,code):
    require(len(ALL)==51 and len(code)==77,"size")
    stream=iter(records)
    require(next(stream)==dict(event="START",waves=WAVES,calls=0,code=code),"bindings")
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
            require(next(stream)==dict(event="BOUND",role=role,count=283,calls=0),"preflight")
            for name in PATHS:
                for event in ("BEGIN","DONE"):
                    require(next(stream)==dict(event=event,name=name),"book order")
            seal=next(stream)
            require(seal["event"]=="SEALED" and seal["role"]==role and seal["calls"]==0 and
                    set(seal["files"])==set(KEYS) and all(map(digest,seal["files"].values())) and
                    count(seal["used"]) and seal["used"]>=1048576+4096*len(KEYS),"table digests")
            used[role]+=seal["used"]
        event=next(stream)
        meta=event["summary"]
        details=event["details"]
        require(event["event"]=="MATCH" and set(meta)==ALL and set(details)==set(KEYS) and
                all(meta[k]["rows"]==v for k,v in SIZES.items()) and
                all(digest(x["sha"]) and count(x["rows"]) and count(x["bytes"]) and x["bytes"]>0
                    for x in meta.values()),"summary seals")
        require(event["calls"]==0 and event["signs"]==expected(label) and
                math.isfinite(event["seconds"]) and event["seconds"]>0,"signs and time")
        require(all(0<=x["max_abs"]<=2e-12 and count(x["rows"]) for x in details.values()) and
                all(details[k]["max_abs"]==0 for k in ("F","G","W","I")),"role comparison")
        for key in ("P","O","S","C","V"):
            require(details[key]["rows"]==SIZES[key],"parquet to csv")
        require(details["W"]["rows"]==1032 and details["I"]["rows"]==31042
                and details["F"]["rows"]==37*31042,"dates and matches")
        total+=sum(t["bytes"]+4096 for t in meta.values())+262144
        receipts[label]=seals,meta
    require(max(used.values())<MAX-24*1024**2 and total<24*1024**2 and
            list(stream)==[dict(event="PASS",calls=0,parquet=used,csv=total)],"budget")
    return receipts


def verify(pin):
    require(digest(pin),"reference SHA")
    raw=checked_bytes(HERE/"synthetic01.jsonl")
    require(sha(raw)==pin,"receipt digest")
    code=versions()
    require(sha(pack(code))==BINDING,"static source")
    return sequence(map(parse_entry,raw.splitlines()),code)


if __name__=="__main__":
    import sys
    pin,=sys.argv[1:]
    for name,(_,items) in verify(pin).items():
        print(name,sum(x["rows"] for x in items.values()),len(items))
    print(pin)
