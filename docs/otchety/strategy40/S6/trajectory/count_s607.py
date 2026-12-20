"""CHECK fixes S606. A subsequent S507 counter is admissible only via the signed S607 release."""
import re
from execute_s607 import COORD,checked_bytes,parse_entry,packed,require,sha

PREVIOUS="51a2193543e01a2a39e7126892995b17299f7c72adf3b9989a66fcf511b3c1df"
BASE=dict(S5=9743,S6=11287)
AFTER=dict(S5=9795,S6=11287)
LINE=b"S5=9795 S6=11287 N=21082"
LINK=b"COUNT=S507_COUNT_01.json SHA256="


def ids(record,strategy,base):
    require(record["event"]=="PASS" and packed(record["current"])==packed(base)
            and type(record["N"]) is int and record["N"]==sum(base.values()),"counter receipt")
    entries=record["publications"]
    require([e["role"] for e in entries]==["author","independent"] and
            all(e["strategy"]==strategy and type(e["ids"]) is list and len(e["ids"])==26
                for e in entries),"role sequence")
    unique={v for e in entries for v in e["ids"]}
    require(len(unique)==52 and all(isinstance(k,str) and re.fullmatch(r"[a-f0-9]{32}",k)
                                    for k in unique),"duplicate starts")
    return unique


def previous(raw):
    require(sha(raw)==PREVIOUS,"prior act")
    return ids(parse_entry(raw),"S6",BASE)


def release(raw):
    lines=raw.splitlines()
    signature=[s for s in lines if s.lstrip().startswith(b"COUNT=")]
    require([s for s in lines if s.lstrip().startswith(b"S5=")]==[LINE] and
            len(signature)==1 and signature[0].startswith(LINK),"release mismatch")
    digest=signature[0][len(LINK):]
    require(re.fullmatch(b"[a-f0-9]{64}",digest),"release digest")
    return digest.decode("ascii")


def verify(prev,next_raw,raw):
    require(release(raw)==sha(next_raw),"act signature")
    original=previous(prev)
    last=parse_entry(next_raw)
    require(last["previous"]==PREVIOUS,"count lineage")
    fresh=ids(last,"S5",AFTER)
    require(len(original|fresh)==104 and last["N"]==sum(BASE.values())+len(fresh),"reused starts")
    return dict(AFTER,N=sum(AFTER.values()))


def counts(raw):
    release(raw)
    return verify(checked_bytes(COORD/"S606_COUNT_01.json"),checked_bytes(COORD/"S507_COUNT_01.json"),raw)
