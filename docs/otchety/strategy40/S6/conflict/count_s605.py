"""Unique immutable counter baseline after S5-05, before any S6-05 R invocation."""
import re
from execute_s605 import COORD,checked_bytes,parse_entry,packed,require,sha

PREVIOUS="f0007ef0094b7b821a8c53283ce8b636c3ee37ef1c040b7b7e0b39c771afeff4"
COUNT="1b42f6564a7a8316050a18a98907908273b0ab74ba6748f362ee79fdb2472316"
LINE=b"S5=9691 S6=11197 N=20888"
LINK=b"COUNT=S505_COUNT_01.json SHA256="+COUNT.encode()


def ids(record,strategy,size,base):
    require(record["event"]=="PASS" and packed(record["current"])==packed(base)
            and type(record["N"])==int and record["N"]==sum(base.values()),"counter receipt")
    entries=record["publications"]
    require([e["role"] for e in entries]==["author","independent"] and
            all(e["strategy"]==strategy and len(e["ids"])==size for e in entries),"role sequence")
    unique={v for e in entries for v in e["ids"]}
    require(len(unique)==2*size and all(re.fullmatch(r"[a-f0-9]{32}",x) for x in unique),"duplicate starts")
    return unique


def verify(prev,next_raw,raw):
    lines=raw.splitlines()
    require([s for s in lines if s.lstrip().startswith(b"S5=")]==[LINE] and
            [s for s in lines if s.lstrip().startswith(b"COUNT=")]==[LINK],"release mismatch")
    require(sha(prev)==PREVIOUS and sha(next_raw)==COUNT,"stale baseline")
    first,last=parse_entry(prev),parse_entry(next_raw)
    require(last["previous"]==PREVIOUS,"count lineage")
    original=ids(first,"S6",20,dict(S5=9639,S6=11197))
    fresh=ids(last,"S5",26,dict(S5=9691,S6=11197))
    require(len(original|fresh)==92 and last["N"]==first["N"]+len(fresh),"reused starts")
    return dict(S5=9691,S6=11197,N=20888)


def counts(raw):
    return verify(checked_bytes(COORD/"S604_COUNT_01.json"),checked_bytes(COORD/"S505_COUNT_01.json"),raw)
