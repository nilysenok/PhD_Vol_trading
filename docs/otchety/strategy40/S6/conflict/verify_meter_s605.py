"""Verify recovered usage against every measurement reported in the 02 synthetic journal."""
from pathlib import Path
import base64
import struct
import zlib
import json
from hashlib import sha256

HERE=Path(__file__).resolve().parent
LIMIT=3*2**30
OTHER=6*2**30
PLAN="e01d5ed7f41004e7b551e4aadbcd15653f413bb5b0ca5dc33c228e1fbe97870b"
RUNNER="f525715d9db79740edf37b4ece8e1cfbf47e5aa95cf8abb8c87c35a55e626ae8"


def require(x,label):
    if not x:
        raise ValueError(label)


def trace(seal,entries):
    payload=seal["trace"]
    raw=zlib.decompress(base64.b64decode(payload["encoded"],validate=True))
    sequence=list(struct.iter_unpack("!hq",raw))
    require(len(sequence)==payload["count"] and seal["pending"] in (OTHER,OTHER+LIMIT),"trace")
    outstanding=seal["initial"]
    positive=negative=0
    values=[]
    slots=[0]*len(entries)
    blocks=[]
    for i,(tag,diff) in enumerate(sequence):
        original=outstanding
        outstanding-=diff
        positive+=max(0,diff)
        negative+=max(0,-diff)
        require(outstanding>=LIMIT+seal["pending"] and positive<=LIMIT,"reserve")
        values.append(dict(before=original,after=outstanding,change=diff,step=tag,probe=i,observed=positive))
        if tag>=0:
            slots[tag]+=1
            require(tag==len(blocks)//3,"ordering")
            blocks.append(diff)
        else:
            require(tag==(-1 if not blocks else -2),"boundaries")
    require(positive==seal["observed"] and outstanding==seal["last"] and
            negative==payload["increases"] and positive-negative==seal["initial"]-seal["last"],"accounting")
    require(sorted(values,key=lambda q:-q["change"])[:8]==payload["largest"],"large changes")
    require(slots==[3]*397,"three probes")
    running=[sum(max(x,0) for x in blocks[j::3]) for j in range(3)]
    excess=[(blocks[i*3+2]-e["charge"],i,e["key"],blocks[i*3+2]) for i,e in enumerate(entries)]
    return dict(measured=positive,released=negative,phases=running,other=positive-sum(running),
                largest=sorted(excess,reverse=True)[:3],probes=len(values))


def verify(path,h):
    require(path==HERE/"crash02.jsonl" and path==path.resolve(),"journal")
    raw=path.read_bytes()
    plan=(HERE/"forecast01.jsonl").read_bytes()
    require(sha256(raw).hexdigest()==h and sha256(plan).hexdigest()==PLAN,"pins")
    first,*items,_=map(json.loads,plan.splitlines())
    events=list(map(json.loads,raw.splitlines()))
    require([e["event"] for e in events]==["START","FIT","ROOT"]+
            ["LOAD_START","CRASH","RECOVERED"]*2+["PASS"],"terminal")
    start=events[0]
    require(start["forecast"]==PLAN and start["runner"]==RUNNER and start["reserve"]==start["limit"]==LIMIT
            and start["additional"]==OTHER and start["calls"]==0,"scope")
    result={}
    for i,role in enumerate(("author","independent")):
        entry,interruption,recovery=events[3+3*i:6+3*i]
        require(entry["role"]==interruption["role"]==recovery["role"]==items[i]["role"]==role,"role")
        seal=interruption["seal"]
        require(interruption["code"]==73 and interruption["probe"] and recovery["duplicate_rejected"]
                and recovery["terminal"]["status"]=="INTERRUPTED" and
                seal["pending"]==OTHER+(1-i)*LIMIT and seal["prefix"]==recovery["prefix"],"recovery")
        check=trace(seal,items[i]["entries"])
        free=seal["last"]
        observed=seal["observed"]
        for k in ("before_recovery","before_slot","after_recovery"):
            require(recovery[k]>=LIMIT+seal["pending"],"kept free")
            observed+=max(0,free-recovery[k])
            free=recovery[k]
        # Emergency writes have one additional internal probe. Only its charge survives.
        gap=recovery["observed"]-observed
        estimate=seal["estimate"]+32768+294912
        billed=max(recovery["observed"],estimate)
        require(gap>=0 and recovery["estimated"]==estimate and billed==recovery["charged"]
                and LIMIT-billed==recovery["remaining"]>=0,"bill")
        result[role]=dict(**check,after=recovery['observed'],internal=gap,charged=billed,remaining=LIMIT-billed,
                          logical=recovery["logical"],excess=billed-items[i]["reserved"])
    return result


if __name__=="__main__":
    import sys
    print(json.dumps(verify(HERE/"crash02.jsonl",sys.argv[1]),sort_keys=True))
