"""Unique immutable counter baseline after S5-06, before any S6-06 R invocation."""
import re
from execute_s606 import COORD,checked_bytes,parse_entry,packed,require,sha

PREVIOUS="c4e287c0fc97997f6783767fa6df2a70b6145aacce6dc17c46b949d6fde29eba"
COUNT="539d77f1667ad8106d43af9d34198725fb844ffce8153231df0b9b30b8b01bd3"
LINE=b"S5=9743 S6=11235 N=20978"
LINK=b"COUNT=S506_COUNT_01.json SHA256="+COUNT.encode()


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
    original=ids(first,"S6",19,dict(S5=9691,S6=11235))
    fresh=ids(last,"S5",26,dict(S5=9743,S6=11235))
    require(len(original|fresh)==90 and last["N"]==first["N"]+len(fresh),"reused starts")
    return dict(S5=9743,S6=11235,N=20978)


def counts(raw):
    return verify(checked_bytes(COORD/"S605_COUNT_01.json"),checked_bytes(COORD/"S506_COUNT_01.json"),raw)
