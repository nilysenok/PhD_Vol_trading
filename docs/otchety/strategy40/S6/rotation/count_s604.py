"""One immutable predecessor, selected by the signed release after transfer."""
import os
import re
from execute_s604 import COORD,checked_bytes,parse_entry,packed,require,sha

PREVIOUS="d6d458a1920681301d7edaa3564e6c63a7ee003215f7472199021816f0e025e2"
NAMES=("S503_COUNT_01.json","S504_COUNT_01.json")


def decode(raw):
    rows=re.findall(rb"^S5=([0-9]+) S6=([0-9]+) N=([0-9]+)$",raw,re.M)
    refs=re.findall(rb"^COUNT=(S50[34]_COUNT_01[.]json) SHA256=([0-9a-f]{64})$",raw,re.M)
    require(len(rows)==len(refs)==1 and len(re.findall(rb"^COUNT=",raw,re.M))==1 and
            len(re.findall(rb"^S5=",raw,re.M))==1,"unique count record")
    a,b,n=map(int,rows[0])
    name,pin=(x.decode("ascii") for x in refs[0])
    require(a==(9587 if name==NAMES[0] else 9639) and b==11157 and n==a+b and
            all(str(k).encode()==z for k,z in zip((a,b,n),rows[0])),"counter mismatch")
    return dict(S5=a,S6=b,N=n),name,pin


def verify(prev,next_raw,raw):
    initial,name,pin=decode(raw)
    require(sha(prev)==PREVIOUS and (next_raw is not None)==(name==NAMES[1]),"stale release")
    body=prev if next_raw is None else next_raw
    require(sha(body)==pin,"receipt SHA")
    record=parse_entry(body)
    require(record["event"]=="PASS" and
            packed(record["current"])==packed(dict(S5=initial["S5"],S6=initial["S6"])) and
            type(record["N"])==int and record["N"]==initial["N"],"counter receipt")
    if next_raw is not None:
        require(record["previous"]==PREVIOUS,"count lineage")
    entries=record["publications"]
    size=24 if next_raw is None else 26
    require([e["role"] for e in entries]==["author","independent"] and
            all(e["strategy"]=="S5" and len(e["ids"])==size for e in entries),"role sequence")
    ids={v for e in entries for v in e["ids"]}
    require(len(ids)==2*size and all(re.fullmatch(r"[a-f0-9]{32}",x) for x in ids),"duplicate starts")
    if next_raw is not None:
        old={v for e in parse_entry(prev)["publications"] for v in e["ids"]}
        require(not old.intersection(ids),"reused starts")
    return initial


def counts(raw):
    prior,current=(COORD/n for n in NAMES)
    return verify(checked_bytes(prior),checked_bytes(current) if os.path.lexists(current) else None,raw)
