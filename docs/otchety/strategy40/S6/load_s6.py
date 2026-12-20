"""Estimate S6-01 synthetic trees with maximal row counts. No market data or strategy calls."""
from pathlib import Path
import json
import os
import sys
import time
import resource
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"preflight"))
from envelope import (DAYS,WEEK,STD,RAW,D,W,RW,RD,ROLES,VIEWS,TEMP,require,
                      sha,market,column,limit as bound)
from forecast import MARGIN,SERVICE,GIB,META,BLOCK,patch_bytes,plan,journal
from c131_budget import checked_bytes

EDGE=TEMP/"S601_edge_01"
EXPECTED="5ccf527de757931998a31e8aebd1dbf218d750e9978bc308712bbbdf51bce10c"
PATHS=["source","CTRL","REF","N","RA","A","UB","B","HC","C","review"]


def limit(policy,view,table):
    if policy=="source":
        if table.startswith("rate_"):
            return DAYS
        return dict(original_raw=RAW,normalized_raw=RAW,original_dividends=D,normalized_dividends=D,
                    index_days=DAYS,index_bars=STD//17)[table]
    if policy=="review":
        return dict(rights=RW,panels=8*RD,support=9*2*9,ranks=2*8*RW)[table]
    if policy=="CTRL":
        return bound(policy,view,table)
    if table in ("opportunities","prefix"):
        return W*(3 if table=="prefix" else 1)
    return bound("REF118","primary",table)


def inventory(role):
    raw=checked_bytes(EDGE/"wave.jsonl")
    require(sha(raw)==EXPECTED,"synthetic publication")
    events=[json.loads(line) for line in raw.splitlines()]
    require(events[-1]["event"]=="PASS","paired synthetic proof")
    files=next(e["inventory"] for e in events if e["event"]=="PUBLISHED" and e["role"]==role)
    result={}
    for name,pin in files.items():
        path=EDGE/role/name
        data=checked_bytes(path)
        require(sha(data)==pin,"synthetic file")
        if not name.endswith(".parquet"):
            continue
        arrow=pq.ParquetFile(pa.BufferReader(data))
        fields=[(f.name,str(f.type),f.nullable) for f in arrow.schema_arrow]
        p,v=path.parent.name,""
        if p not in ("source","review"):
            p=bytes.fromhex(path.parent.parent.name.split("_")[1]).decode().split(":")[1]
            v=path.parent.name
        key=(p,v,path.stem)
        require(key not in result and arrow.metadata.num_rows<=limit(*key),"shape "+name)
        result[key]=fields
    require(len(result)==244 and len([t for p,v,t in result if t=="positions"])==12,"table count")
    return sorted(result.items(),key=lambda z:(PATHS.index(z[0][0]),(VIEWS+("",)).index(z[0][1]),z[0][2]))


def serialize(tag,fields):
    p,v,t=tag
    n=limit(*tag)
    seed=int(sha("/".join(tag).encode())[:8],16)
    fixed={}
    if t in ("positions","normalized_raw","original_raw"):
        fixed=market(n,seed,v.startswith("original") or t=="original_raw")
        seed=132
    if t in ("source_native","source_common","evening","crossings","source_calendar","opportunities",
             "prefix") or t.startswith("c105_"):
        seed=131
    cols={}
    for offset,(name,ty,_) in enumerate(fields):
        if name in fixed:
            values=fixed[name]
        elif name in ("simple_sum","weight_sum"):
            gen=np.random.default_rng(seed+offset)
            values=np.array([f"{q}/1125899906842624" for q in gen.integers(10**14,10**18,n)],object)
        else:
            values=column(name,ty,n,seed+offset,t)
        cols[name]=values
    frame=pd.DataFrame(cols,copy=False)
    orig=[(f.name,str(f.type),f.nullable) for f in pa.Schema.from_pandas(frame,preserve_index=False)]
    require(orig==fields,"schema "+str(tag)+" "+str(set(orig)^set(fields)))
    row_group=dict(row_group_size=n) if t=="positions" else {}
    blob=frame.to_parquet(index=False,engine="pyarrow",compression="zstd",compression_level=5,**row_group)
    check=pq.ParquetFile(pa.BufferReader(blob))
    require(check.metadata.num_rows==n and (not row_group or check.num_row_groups==1),"row count")
    return blob,tuple((c,str(ty)) for c,ty in frame.dtypes.items())


def produce(role):
    hashes,previous,items,payloads={},{},[],[]
    unit=os.statvfs(TEMP).f_frsize
    for tag,fields in inventory(role):
        blob,schema=serialize(tag,fields)
        digest=sha(blob)
        full=((len(blob)+unit-1)//unit)*unit
        cost=full
        i=len(items)
        if tag[-1]=="positions":
            src=previous.setdefault((sha(blob[:BLOCK]),schema),i)
            if src!=i:
                cost=min(full,patch_bytes(payloads[src],blob))
        else:
            src=hashes.setdefault(digest,i)
            if src!=i:
                cost=0
                blob=payloads[src]
        items.append(dict(key="/".join(tag),rows=limit(*tag),sha=digest,logical=len(blob),
                          clone=src if src!=i else None,charge=cost+META,full=full+META))
        payloads.append(blob)
    return items,payloads


def signature():
    files=[Path(__file__),HERE/"WAVE01.md",HERE/"LOAD01.md",HERE/"store01.py",HERE/"source01.py",
           HERE/"wave01.py",HERE/"compare01.py",HERE/"fixture01.py"]
    files += [HERE/"preflight"/p for p in ("forecast.py","envelope.py","rupture.py","LIMITS2.md")]
    from envelope import KRUGI
    files += [KRUGI/k for k in ("c131_budget.py","c131_storage.py","archive_prefix_r.py",
                                "c131_generated_descriptors.json")]
    return {p.name:sha(checked_bytes(p.resolve())) for p in files}


def run(dest):
    require(dest.parent==HERE and dest.suffix==".jsonl","S6 proof")
    started=time.monotonic()
    with dest.open("xb") as stream:
        emit=journal(stream)
        sig=signature()
        emit("START",inputs=sig,edge=EXPECTED,full=RAW,standard=STD,limit=GIB,calls=0)
        try:
            ok=True
            for role in ROLES:
                items,payloads=produce(role)
                entry=plan(role,items)
                emit("FORECAST",**entry)
                ok &= entry["reserved"]<=GIB
                print(role,entry["reserved"],entry["rows"],flush=True)
                del payloads
            require(signature()==sig,"code changed")
            emit("FIT" if ok else "OVER_LIMIT",elapsed=time.monotonic()-started,
                 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise


if __name__=="__main__":
    run(Path(sys.argv[1]).absolute())
