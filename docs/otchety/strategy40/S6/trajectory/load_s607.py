"""In-memory artificial stress only. No path to bars, market books or a strategy callback."""
from collections import Counter
import math
import os
from pathlib import Path
import random
import resource
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from fields_s607 import ARM,BRANCHES,NAMES,POSITIONS
from schemas_s607 import HERE,KRUGI,PATHS,ROLES,MATRIX,fingerprint,sha,require
from profile_s607 import SCHEMA,PRINTS,CHANGES,headers
sys.path.insert(0,str(HERE.parent))
from load_s6 import (DAYS,RAW,STD,D,RW,RD,TEMP,VIEWS,market,column,bound,checked_bytes,
                     GIB,BLOCK,META,MARGIN,SERVICE,patch_bytes,plan,journal)

CAP=OTHER=3*GIB
EXPECTED={"source":14527833,"CTRL":24722226,"REF":12050659,"day":90953052,
          "combined":91698060,"review":4221784}
BYTES={"trace":72792800,"exact":65903718,"move_exact":65903718}
LONG={"trace":6075,"exact":6063,"move_exact":6063}
COMMON=("source_native","source_common","evening","crossings","source_calendar","opportunities","prefix")


def limit(policy,view,table):
    if policy=="source":
        if table.startswith("rate_"):
            return DAYS
        return dict(original_raw=RAW,normalized_raw=RAW,original_dividends=D,normalized_dividends=D,
                    index_days=DAYS,index_bars=STD//17)[table]
    if policy=="review":
        return dict(rights=RW,panels=25*RD,support=242,ranks=50*RW,holds=25*RW,charges=25*RW)[table]
    if policy=="CTRL":
        return bound(policy,view,table)
    require(policy in NAMES and view=="primary","policy identity")
    if table in ("events","decisions") and policy.startswith("E_"):
        return 2*RW
    if policy!="REF" and table in ("opportunities","prefix","events","decisions","campaigns"):
        return RW
    return bound("REF118","primary",table)


def inventory(role,emit=None):
    current,fields=headers(role)
    totals=Counter()
    result=[]
    for key,types in fields.items():
        p,v,t=tag=tuple(key.split("/"))
        n=limit(*tag)
        require(0<=current[key]["rows"]<=n,"length "+key)
        require((not n)==(p=="CTRL" and t=="events"),"capacity "+key)
        require(not n or all(field[1]!="null" for field in types),"field "+key)
        totals[p if p in ("CTRL","source","review","REF") else "day" if p in BRANCHES else "combined"]+=n
        result.append((tag,types))
    require(totals==EXPECTED and sum(totals.values())==238173614,"upper rows")
    require(sum(tag[2]=="positions" for tag,_ in result)==29 and
            [limit("CTRL",v,"positions") for v in VIEWS[:4]]==[STD,STD,STD,RAW] and
            [limit("CTRL",v,"trades") for v in VIEWS[:4]]==[780538,682958,682958,682958],"CTRL")
    if emit:
        emit("SCHEMA",role=role,source=SCHEMA,before=PRINTS[role][0],after=PRINTS[role][1],
             types=CHANGES[role],totals=totals,files=len(result))
    return sorted(result,key=lambda z:(PATHS.index(z[0][0]),(VIEWS+("",)).index(z[0][1]),z[0][2]))


def stress(k,n,seed):
    rng=random.Random(seed)
    if k=="trace":
        def record(i):
            a,b=(4201,3177) if i%128==0 else (124,124)
            x=rng.getrandbits(a)|(1<<(a-1))|1
            y=rng.getrandbits(b)|(1<<(b-1))|1
            while math.gcd(x,y)!=1:
                y=rng.getrandbits(b)|(1<<(b-1))|1
            return str(x)+"/"+str(y)
        return np.array([record(i) for i in range(n)],object)
    if k in ("exact","move_exact"):
        def posting(i):
            heavy=i%128==0
            x=rng.randrange(10**637,1<<2117) if heavy else rng.getrandbits(124)|(1<<123)
            return ("-" if i%2==0 else "")+str(x|1)+"/"+str(1<<(1074 if heavy else 123))
        return np.array([posting(i) for i in range(n)],object)
    if k=="proof":
        return np.array([rng.randbytes(32).hex() for i in range(n)],object)
    if k=="signs":
        return np.array(["".join(rng.choices("0+-",k=8)) for i in range(n)],object)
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
    if t in COMMON or t.startswith("c105_"):
        seed=131
    cols,counts={},{}
    for offset,(name,ty,_) in enumerate(fields):
        if name in fixed:
            values=fixed[name]
        elif name in ("ref_id","proof","trace","exact","move_exact","signs") and ty=="string":
            values=stress(name,n,seed+offset)
            if name in BYTES:
                maximum=2223 if name=="trace" else 964
                require(all(len(s)==maximum for s in values[::128]) and
                        all(len(s)<=(77 if name=="trace" else 78)
                            for i,s in enumerate(values) if i%128),"length "+name)
                counts[name]=(n,len(values[::128]),sum(map(len,values)))
        elif ty=="int64" and name in POSITIONS:
            values=np.random.default_rng(seed+offset).integers(-1,14,n,dtype=np.int64)
        elif ty=="int64" and (t=="prefix" or name in ("exit_bar","entry_bar","trigger_bar","gaps","zeros")):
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
    require([(x.name,str(x.type),x.nullable) for x in check.schema_arrow]==fields,"output fields")
    return blob,tuple((c,str(ty)) for c,ty in frame.dtypes.items()),counts


def combine(counts):
    totals={k:tuple(sum(rec.get(k,(0,0,0))[j] for rec in counts) for j in range(3)) for k in BYTES}
    for key,(n,long,total) in totals.items():
        minimum=long*(2223 if key=="trace" else 964)
        require(n==25*RW and long==LONG[key] and minimum<=total<=BYTES[key],"string capacity "+key)
    return totals


def produce(role,emit=None):
    hashes,previous,items,payloads={},{},[],[]
    unit=os.statvfs(TEMP).f_frsize
    cache,strings={},[]
    for tag,fields in inventory(role,emit):
        key=tag[-1],tuple(fields)
        if key in cache:
            blob,schema,summary=cache[key]
        else:
            blob,schema,summary=serialize(tag,fields)
            if tag[-1] in ("opportunities","prefix"):
                cache[key]=blob,schema,summary
        strings.append(summary)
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
    lengths=combine(strings)
    if emit:
        emit("STRINGS",role=role,fields=lengths,upper=BYTES)
    return items,payloads


ENGINE={"c131_budget.py":"ed99b8eb857af7f24549fb2e64f808a5d03a4dc7486c041e93a5c73740847161",
        "c131_storage.py":"395cb51747be3aa7597708fa291d4692f411f3dc7334bb89e6f0811a3d91d9ee"}


def signature():
    names=("load_s607.py profile_s607.py test_load_s607.py fields_s607.py schemas_s607.py "
           "test_schemas_s607.py COUNTS.md LIMITS.md TRIALS.md METHOD.md ../load_s6.py "
           "../preflight/forecast.py ../preflight/envelope.py").split()
    local={n:sha(checked_bytes((HERE/n).resolve(strict=True))) for n in names}
    other={n:sha(checked_bytes(KRUGI/n)) for n in ENGINE}
    require(other==ENGINE and SERVICE==16*1024**2 and META==16384 and MARGIN==(256+32)*1024,"budget")
    return dict(local=local,library=other,metadata=SCHEMA)


def reserve():
    stat=os.statvfs(TEMP)
    require(stat.f_bavail*stat.f_frsize>=3*CAP+OTHER,"S5 reserve")


def run(expected):
    started=time.monotonic()
    with (HERE/"forecast01.jsonl").open("xb") as stream:
        emit=journal(stream)
        emit("START",code=expected,script=sha(checked_bytes(Path(__file__).resolve())),matrix=MATRIX,
             metadata=SCHEMA,full=RAW,standard=STD,limit=CAP,reserve=CAP,other=OTHER,calls=0)
        try:
            sig=signature()
            require(fingerprint(sig)==expected,"code")
            emit("PINS",inputs=sig)
            ok=True
            for role in ROLES:
                reserve()
                then=time.monotonic()
                items,payloads=produce(role,emit)
                entry=plan(role,items)
                require(len(items)==548 and entry["rows"]==238173614,"scope")
                emit("FORECAST",**entry,seconds=time.monotonic()-then)
                ok &= entry["reserved"]<=CAP
                print(role,entry["reserved"],entry["without_clone"],entry["rows"],flush=True)
                del payloads
            reserve()
            require(signature()==sig and sha(checked_bytes(HERE/"schemas01.jsonl"))==SCHEMA,"code changed")
            emit("FIT" if ok else "OVER_LIMIT",elapsed=time.monotonic()-started,
                 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise


if __name__=="__main__":
    require(len(sys.argv)==2 and len(sys.argv[1])==64,"expected SHA of code and description")
    run(sys.argv[1])
