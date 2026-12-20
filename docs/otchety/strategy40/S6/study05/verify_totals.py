"""Small synthetic signatures only. Independent replay of the audit receipt."""
from decimal import Decimal
from sample_totals02 import HERE,FAILED,MAX,GIB,LIMIT,checked_bytes,parse_entry,sha,signatures,require
from verify_samples import LABELS,PIN,verify
from publish_s605 import PATHS


def receipt(pin):
    prior=checked_bytes(HERE/"totals01.jsonl")
    require(sha(prior)==FAILED and parse_entry(prior.splitlines()[-1])["event"]=="ERROR","attempt 01")
    start=parse_entry(prior.splitlines()[-2])
    used,nbytes=start["parquet"],start["bytes"]
    raw=checked_bytes(HERE/"totals02.jsonl")
    require(sha(raw)==pin,"receipt")
    events=iter(map(parse_entry,raw.splitlines()))
    require(next(events)==dict(event="START",code=signatures(),calls=0,synthetic=PIN,
                                failed=FAILED,limit=MAX,reserve=8*GIB),"start")
    require(next(events)==dict(event="PRIOR",parquet=used,csv=nbytes),"prefix")
    original=verify()
    bound=map(parse_entry,checked_bytes(HERE/"synthetic01.jsonl").splitlines())
    costs=[e["used"] for e in bound if e["event"]=="SEALED" and e["role"]=="author"]
    require(len(costs)==3,"size")
    for label,cost in zip(LABELS,costs):
        pins,summary=original[label]
        require(next(events)==dict(event="SUBSET",role="author",pin=pins["author"],files=188,label=label),
                "author signature")
        for p in PATHS:
            for tag in ("BEGIN","DONE"):
                require(next(events)==dict(event=tag,name=p),"order")
        size=sum(obj["bytes"]+4096 for obj in summary.values())+262144
        require(next(events)==dict(event="CONFIRMED",files=30,bytes=size,parquet=cost,label=label),"CSV budget")
        used+=cost
        nbytes+=size
        check=next(events)
        blocked="time signals composition V matched omissions support sensitivity P orientation masks days".split()
        require(check["event"]=="AUDIT" and check["label"]==label and check["blocked"]==blocked and
                0<=Decimal(check["worst"])<=Decimal("2e-10") and check["checks"]>0,"receipt tests")
        print(label,cost,size,check["checks"],check["worst"],len(blocked))
    require(next(events)==dict(event="SEALED",files=original["matrix_01"][1],label="matrix_01"),"publication")
    require(used<MAX-LIMIT and nbytes<LIMIT and
            list(events)==[dict(event="PASS",calls=0,parquet=used,csv=nbytes)],"budget or terminal")
    return used,nbytes


if __name__=="__main__":
    import sys
    print(receipt(sys.argv[1]))
