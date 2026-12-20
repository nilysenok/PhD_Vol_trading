"""Fresh maximum-size synthetic serialization. No trading callback or history access."""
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

from pair_audit_s603 import source,HERE,WAVES,pins
from source_s603 import STRINGS,NAMES,ARM,route,INDICES
from screen_s603 import checked,GROUPS,PAIRS,EXTRA
from load_s6 import (DAYS,STD,RAW,D,W,RW,RD,ROLES,VIEWS,TEMP,require,sha,market,column,bound,
                     checked_bytes,GIB,META,BLOCK,patch_bytes,plan,journal,SERVICE,signature as inherited)
from envelope import KRUGI

CASE = "matrix_02"
EXPECTED = WAVES[CASE]
CAP = 2*GIB
PATHS = ("source",*ARM,"review")
PRIOR = "bb53134bb1941b3f49d2f2c5d7258a56ff696cc8335e0e11986293e4966bdce3"
DESCRIPTOR = "0205b070e2dafff65868fd876640c17fa2360c0be0e726ef1ae1af4f2e2c6207"


def limit(policy,view,table):
    if policy=="source":
        if table.startswith("rate_"):
            return DAYS
        return dict(original_raw=RAW,normalized_raw=RAW,original_dividends=D,normalized_dividends=D,
                    index_days=DAYS,index_bars=STD//17)[table]
    if policy=="review":
        return dict(rights=RW,panels=11*RD,support=len(PAIRS+EXTRA)*2*len(GROUPS),ranks=22*RW)[table]
    if policy=="CTRL":
        return bound(policy,view,table)
    require(policy in NAMES and view=="primary","policy identity")
    if policy!="REF" and table in ("opportunities","prefix","events","decisions"):
        return RW
    return bound("REF118","primary",table)


def confirm_ctrl(role,items):
    data = checked_bytes(HERE.parent/"forecast01.jsonl")
    require(sha(data)==PRIOR and sha(checked_bytes(KRUGI/"c131_generated_descriptors.json"))==DESCRIPTOR,
            "inherited shape")
    previous = json.loads(data.splitlines()[1+ROLES.index(role)])
    expected = {p["key"]:p["rows"] for p in previous["entries"] if p["key"].startswith("CTRL/")}
    actual = {"/".join(k):limit(*k) for k,_ in items if k[0]=="CTRL"}
    require(actual==expected and len(actual)==56,"control limits")
    require([actual["CTRL/"+v+"/positions"] for v in VIEWS[:4]]==[STD,STD,STD,RAW] and
            [actual["CTRL/"+v+"/trades"] for v in VIEWS[:4]]==[780538,682958,682958,682958],"CTRL 355")


def confirm_rights(paths,rows):
    def frame(name,key):
        return pd.read_parquet(pa.BufferReader(checked_bytes(paths[name,key])))
    f=frame("review","rights")
    checked(f)
    dates=pd.DatetimeIndex(frame("REF","source_calendar").date)
    target=dates[(dates.year>=2015)&(dates.dayofweek<5)]
    require(len(f)==rows==17*len(target) and f.den.isin(target).all(),"all dates and papers")
    for p in NAMES[1:]:
        data=frame(p,"opportunities")
        require(data.equals(f[list(data)]) and len(data)==len(f),"all rights "+p)
        prefix=frame(p,"prefix")
        require(prefix.source_id.equals(data.source_id),"all prefixes "+p)
        require(route({"opportunities":data},p).equals(frame(p,"events")),"event trace "+p)
        if p=="ALL":
            for j,r in enumerate(prefix.itertuples()):
                slots=[int(x) for x in r.slots.split(",")]
                row=data.iloc[j]
                require(len(slots)==64 and slots[:17].count(-1)==row.e_missing and
                        slots[17:].count(-1)==row.missing and row.bar==slots[-1],"prefix slots")
                seq=json.loads(r.trace)
                expected=list(range(row.j,47)) if row.j>=0 else []
                require([item[0] for item in seq]==expected and bool(r.source_id),"trace")
                for k in INDICES:
                    idx=row[k]
                    require(row[k+"_minute"]==(610+10*idx if idx>=0 else -1) and
                            (idx<0 or 0<=idx<=46 and slots[17+idx]>=0),"event time")
    return len(f)


def inventory(role):
    root,summary=source(CASE)
    paths,items={},{}
    for file in (root/role).rglob("*.parquet"):
        table=pq.ParquetFile(pa.BufferReader(checked_bytes(file)))
        key,v=file.parent.name,""
        if key not in ("source","review"):
            key=bytes.fromhex(file.parent.parent.name.split("_")[1]).decode().split(":")[1]
            v=file.parent.name
        tag=(key,v,file.stem)
        require(tag not in items and table.metadata.num_rows<=limit(*tag),"shape "+str(tag))
        items[tag]=[(f.name,str(f.type),f.nullable) for f in table.schema_arrow]
        if key!="CTRL":
            paths[key,file.stem]=file
    require(len(items)==270 and len([t for p,v,t in items if t=="positions"])==15,"table inventory")
    confirm_ctrl(role,items.items())
    confirm_rights(paths,summary["opportunities"])
    return sorted(items.items(),key=lambda z:(PATHS.index(z[0][0]),(VIEWS+("",)).index(z[0][1]),z[0][2]))


def stress(k,n,seed):
    rng=np.random.default_rng(seed)
    if k=="slots":
        numbers=rng.integers(1,RAW//17,(n,64))
        return np.array([",".join(map(str,row.tolist())) for row in numbers],object)
    if k=="trace":
        def record():
            ratios=rng.integers(1,2**62,(47,4)).tolist()
            states=rng.integers(-1,2,(47,2)).tolist()
            return json.dumps([[i,str(a*2**62+b)+"/"+str(3*2**78),str(c)+"/"+str(d),x,y]
                               for i,((a,b,c,d),(x,y)) in enumerate(zip(ratios,states))],separators=(",",":"))
        return np.array([record() for _ in range(n)],object)
    if k in STRINGS:
        return np.array([str(a*2**62+b)+"/"+str(c*2**62+d)
                         for a,b,c,d in rng.integers(1,2**62,(n,4)).tolist()],object)
    if k=="ref_id":
        return column("source_id","string",n,seed,"rights")
    return np.array([str(q) for q in rng.integers(-10000,10000,n)],object)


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
        elif name in ("slots","trace","ref_id",*STRINGS):
            values=stress(name,n,seed+offset)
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
    cache={}
    for tag,fields in inventory(role):
        key=tag[-1],tuple(fields)
        if key in cache:
            blob,schema=cache[key]
        else:
            blob,schema=serialize(tag,fields)
            if tag[-1] in ("opportunities","prefix"):
                cache[key]=blob,schema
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
                require(payloads[src]==blob,"payload equality")
                cost=0
                blob=payloads[src]
        items.append(dict(key="/".join(tag),rows=limit(*tag),sha=digest,logical=len(blob),
                          clone=src if src!=i else None,charge=cost+META,full=full+META))
        payloads.append(blob)
    return items,payloads


def signature():
    extra=[Path(__file__),HERE/"LIMITS.md",HERE/"TRIALS.md",HERE/"pair_audit_s603.py",HERE/"DECISION.md",
           HERE.parent/"balance/VECTOR.md",HERE.parent/"load_s6.py",HERE.parent/"forecast01.jsonl"]
    return dict(local={p.name:sha(checked_bytes(p.resolve())) for p in extra},
                basic=pins(),inherited=inherited())


def run(dest):
    require(dest.parent==HERE and dest.suffix==".jsonl","S6 proof")
    started=time.monotonic()
    with dest.open("xb") as stream:
        emit=journal(stream)
        sig=signature()
        emit("START",inputs=sig,matrix=EXPECTED,full=RAW,standard=STD,limit=CAP,reserve=CAP,calls=0)
        try:
            ok=True
            for role in ROLES:
                items,payloads=produce(role)
                entry=plan(role,items)
                emit("FORECAST",**entry)
                ok &= entry["reserved"]<=CAP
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
