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

from pair_audit_s606 import source,HERE,WAVES,pins,read
from events_s606 import NAMES,ARM
from fields_s606 import EVENTS_AT,PREFIX
from events_s606 import WEEKDAYS,SYMBOLS,route
from coverage_s606 import validate
from load_s6 import (DAYS,STD,RAW,D,W,RW,RD,ROLES,VIEWS,TEMP,require,sha,market,column,bound,
                     checked_bytes,GIB,META,BLOCK,patch_bytes,plan,journal,SERVICE,signature as inherited)
from envelope import KRUGI

CASE = "matrix_01"
EXPECTED = WAVES[CASE]
CAP = 3*GIB
OTHER = 3*GIB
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
        return dict(rights=RW,panels=25*RD,support=290,ranks=50*RW,holds=25*RW,charges=25*RW)[table]
    if policy=="CTRL":
        return bound(policy,view,table)
    require(policy in NAMES and view=="primary","policy identity")
    if table in ("events","decisions") and policy.startswith("E_"):
        return 2*RW
    if policy!="REF" and table in ("opportunities","prefix","events","decisions","campaigns"):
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
    validate(f)
    grid=pd.MultiIndex.from_product([SYMBOLS,WEEKDAYS])
    require(len(f)==rows==RW and pd.MultiIndex.from_frame(f[["ticker","den"]]).equals(grid),"calendar")
    ref=frame("REF","events")
    require((f.Q==(f.state=="READY")).all() and (f.Q==(f.trace.str.count(";")==8)).all(),"trace")
    for p in NAMES[1:]:
        data=frame(p,"opportunities")
        require(data.equals(f[list(data)]) and len(data)==len(f),"all rights "+p)
        prefix=frame(p,"prefix")
        require(list(prefix)==PREFIX and prefix.source_id.equals(data.source_id),"all prefixes "+p)
        slots=prefix.iloc[:,1:].to_numpy()
        missing=(slots<0).astype(np.int64)@(1<<np.arange(15))
        require(slots.shape==(len(f),15) and (missing==data.gaps).all()
                and (slots[:,-1]==data.bar).all(),"locations")
        for field in EVENTS_AT:
            idx=data[field].to_numpy()
            ok=idx>=0
            require((idx>=-1).all() and (idx<9).all() and (slots[ok,6+idx[ok]]>=0).all()
                    and (np.where(ok,610+idx*10,-1)==data[field+"_minute"]).all(),"first crossing")
        e=frame(p,"events")
        rebuilt=route({"opportunities":data},p,ref)
        pd.testing.assert_frame_equal(e,rebuilt,check_exact=True,check_dtype=False)
        orders=frame(p,"orders")
        buys=frame(p,"campaigns")
        require(orders.source_id.is_unique and not buys.duplicated(["ticker","entered"]).any()
                and set(buys.source_id)==set(orders.loc[orders.status=="filled","source_id"]),"campaigns")
    trades=sum(len(frame(p,"trades")) for p in NAMES)
    require(len(frame("review","holds"))==trades==len(frame("review","charges")) and
            len(frame("review","ranks"))==2*trades and len(frame("review","support"))==290,"review")
    return len(f)


C118={"author":("c118_sides.py","f8db598c9630e428eef67c675f5d3b321c448ecc7293946bc0f55a61eb9b0628"),
      "independent":("c118_independent_source.py","c39dc6d081f056cc637d3ec3b6a5cbec70cd193d683a724aad4e23925f660329")}
CROSSES=dict(ticker="string",bar="int64",direction="int64",level="double",typical="double",
             weight="double",ready="bool",volume_ok="bool",qualified="bool")


def resolve(role,items,hashes):
    """Fill Arrow null only from a named column of a proved same-role donor."""
    updates=[]
    for tag,fields in items.items():
        p,v,t=tag
        for i,(name,ty,nullable) in enumerate(fields):
            if ty!="null":
                continue
            require(p=="REF" and v=="primary" and nullable,"unexpected null "+str((tag,name)))
            if t=="crossings":
                src,expected=C118[role]
                code=checked_bytes(KRUGI/src)
                h=sha(code)
                require(h==expected and ("'"+' '.join(CROSSES)+"'.split()").encode() in code,"crossings")
                require([f[0] for f in fields]==list(CROSSES),"crossing fields")
                kind=CROSSES[name]
            else:
                donor=("Q","primary",t)
                src="/".join(donor)
                h=hashes[donor]
                schema={k:kind for k,kind,_ in items[donor]}
                kind=schema[name]
                require(kind!="null","empty donor")
            fields[i]=(name,kind,nullable)
            updates.append(dict(role=role,key="/".join(tag),name=name,sha=hashes[tag],
                                source=src,source_sha=h,kind=kind))
    return updates


def inventory(role,emit=None):
    root,summary=source(CASE)
    receipt=read(root/"wave.jsonl",EXPECTED)
    pubs=[r["inventory"] for r in map(json.loads,receipt.splitlines())
          if r["event"]=="PUBLISHED" and r["role"]==role]
    published,=pubs
    paths,items,hashes={},{},{}
    for file in (root/role).rglob("*.parquet"):
        blob=checked_bytes(file)
        table=pq.ParquetFile(pa.BufferReader(blob))
        key,v=file.parent.name,""
        if key not in ("source","review"):
            key=bytes.fromhex(file.parent.parent.name.split("_")[1]).decode().split(":")[1]
            v=file.parent.name
        tag=(key,v,file.stem)
        require(tag not in items and table.metadata.num_rows<=limit(*tag),"shape "+str(tag))
        hashes[tag]=sha(blob)
        require(hashes[tag]==published[str(file.relative_to(root/role))],"source changed")
        items[tag]=[(f.name,str(f.type),f.nullable) for f in table.schema_arrow]
        if key!="CTRL":
            paths[key,file.stem]=file
    require(len(items)==548 and sum(t=="positions" for p,v,t in items)==29,"table inventory")
    require(sum(limit(*tag) for tag in items)==238173662,"limits")
    confirm_ctrl(role,items.items())
    confirm_rights(paths,summary["opportunities"])
    def fingerprint():
        return sha(json.dumps(sorted(items.items()),separators=(",",":")).encode())
    before=fingerprint()
    changes=resolve(role,items,hashes)
    if emit:
        emit("SCHEMA",role=role,before=before,after=fingerprint(),resolved=changes)
    return sorted(items.items(),key=lambda z:(PATHS.index(z[0][0]),(VIEWS+("",)).index(z[0][1]),z[0][2]))


def stress(k,n,seed):
    rng=np.random.default_rng(seed)
    def number(bits):
        return (int.from_bytes(rng.bytes((bits+7)//8),"big") % (1<<bits)) | (1<<(bits-1)) | 1
    if k=="trace":
        def record(i):
            a,b=(4201,3177) if i%128==0 else (124,124)
            return ";".join(str(number(a))+"/"+str(number(b)) for _ in range(9))
        return np.array([record(i) for i in range(n)],object)
    if k=="exact":
        return np.array([("-" if i%2==0 else "")+str(number(2117 if i%128==0 else 124))+
            "/"+str(1<<(1074 if i%128==0 else 123)) for i in range(n)],object)
    if k=="proof":
        return np.array([rng.bytes(32).hex() for _ in range(n)],object)
    if k=="ref_id":
        return column("source_id","string",n,seed,"rights")
    raise ValueError(k)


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
        elif name in ("ref_id","proof","trace","exact") and ty=="string":
            values=stress(name,n,seed+offset)
        elif ty=="int64" and (t=="prefix" or name in ("exit_bar","entry_bar","trigger_bar","wait_bar","last","prebar","gaps","zeros")):
            values=np.random.default_rng(seed+offset).integers(-1,RAW//17,n,dtype=np.int64)
        elif ty in ("timestamp[us]","timestamp[ms]"):
            values=column(name,"timestamp[ns]",n,seed+offset,t).astype(ty.replace("timestamp","datetime64"))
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


def produce(role,emit=None):
    hashes,previous,items,payloads={},{},[],[]
    unit=os.statvfs(TEMP).f_frsize
    cache={}
    for tag,fields in inventory(role,emit):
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
    extra=[Path(__file__),HERE/"LIMITS.md",HERE/"TRIALS.md",HERE/"pair_audit_s606.py",HERE.parent/"DECISION06.md",
           HERE/"pair_audit01.jsonl",KRUGI/"c118_sides.py",KRUGI/"c118_independent_source.py",
           HERE.parent/"balance/VECTOR.md",HERE.parent/"load_s6.py",HERE.parent/"forecast01.jsonl"]
    return dict(local={p.name:sha(checked_bytes(p.resolve())) for p in extra},
                basic=pins(),inherited=inherited())


def run(dest):
    require(dest==HERE/"forecast01.jsonl","S6 proof")
    started=time.monotonic()
    with dest.open("xb") as stream:
        emit=journal(stream)
        emit("START",script=sha(checked_bytes(Path(__file__).resolve())),matrix=EXPECTED,
             full=RAW,standard=STD,limit=CAP,reserve=CAP,other=OTHER,calls=0)
        try:
            sig=signature()
            emit("PINS",inputs=sig)
            ok=True
            for role in ROLES:
                stat=os.statvfs(TEMP)
                require(stat.f_bavail*stat.f_frsize>=3*CAP+OTHER,"S5 reserve")
                items,payloads=produce(role,emit)
                entry=plan(role,items)
                emit("FORECAST",**entry)
                ok &= entry["reserved"]<=CAP
                print(role,entry["reserved"],entry["rows"],flush=True)
                del payloads
            stat=os.statvfs(TEMP)
            require(stat.f_bavail*stat.f_frsize>=3*CAP+OTHER,"end reserve")
            require(signature()==sig,"code changed")
            emit("FIT" if ok else "OVER_LIMIT",elapsed=time.monotonic()-started,
                 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise


if __name__=="__main__":
    run(Path(sys.argv[1]).absolute())
