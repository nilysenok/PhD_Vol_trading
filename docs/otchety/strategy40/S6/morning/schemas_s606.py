"""One metadata-only comparison. Never scan any row group or use an unpinned file."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import io
import json
import os

import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
TEMP=HERE.parents[4]/"data/run/strategy40/S6"
PINS={"S606":"09290a0e9568608d6d0cb2baed368262abe79c7ed905516b2b69039640647004",
      "S605":"a51c8b733ed47f08e7f078096f67d55bca621d57a41b5280da1d6de0904007f4"}
ROLES=("author","independent")
FIRST="f461fffda135da5ce69daf49cee1cc6aaee1ab08421fa83fecd146304691f109"


def require(x,msg):
    if not x:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path,h):
    require(path.resolve()==path and path.is_file() and path.stat().st_nlink==1,"location")
    data=path.read_bytes()
    require(sha(data)==h,"digest")
    return data


def keys(tag,role):
    root=TEMP/(tag+"_matrix_01")
    receipt=read(root/"wave.jsonl",PINS[tag])
    rows=list(map(json.loads,receipt.splitlines()))
    require(rows[0]["event"]=="START" and rows[-1]["event"]=="PASS","source")
    published,=[r["inventory"] for r in rows if r["event"]=="PUBLISHED" and r["role"]==role]
    out={}
    for path,h in published.items():
        name=Path(path)
        if name.suffix!=".parquet":
            continue
        require(not name.is_absolute() and ".." not in name.parts,"relative path")
        v=name.parent.name
        if v in ("review","source"):
            p,v=v,""
        else:
            require(name.parent.parent.name.startswith("id_"),"id")
            p=bytes.fromhex(name.parent.parent.name.split("_")[1]).decode().split(":")[1]
        if tag=="S605" and p!="CTRL":
            continue
        key="/".join([p,v,name.stem])
        require(key not in out,"duplicate")
        out[key]=(root/role/path,h)
    require(len(out)==(548 if tag=="S606" else 56),"inventory")
    return out


def describe(sources):
    out={}
    for key,(path,h) in sorted(sources.items()):
        raw=read(path,h)
        f=pq.ParquetFile(io.BytesIO(raw))
        fields=[(x.name,str(x.type),x.nullable) for x in f.schema_arrow]
        out[key]=dict(sha=h,length=len(raw),rows=f.metadata.num_rows,fields=fields)
    return out


def compare(current,older):
    differences={}
    for k,v in current.items():
        p,_,table=k.split("/")
        if p=="CTRL":
            label="S605/"+k
            candidate=older[k]
        elif p=="REF":
            label="S606/Q/primary/"+table
            candidate=current.get(label[5:])
        else:
            label=None
            candidate=None
        cols=v["fields"]
        missing=[x for x,t,n in cols if t=="null"]
        changed={}
        order=None
        if candidate:
            test=candidate["fields"]
            order=[x[0] for x in cols]==[x[0] for x in test]
            types={x:(t,n) for x,t,n in test}
            changed={x:[(t,n),types.get(x)] for x,t,n in cols if (t,n)!=types.get(x)}
        if p=="CTRL" or missing:
            differences[k]=dict(sha=v["sha"],source=label if candidate else None,
                source_sha=candidate["sha"] if candidate else None,null=missing,changes=changed,same_order=order)
    return differences


def run():
    with (HERE/"schemas01.jsonl").open("xb") as out:
        def mark(event,**kw):
            row=dict(event=event,calls=0,time=datetime.now(timezone.utc).isoformat(),**kw)
            out.write((json.dumps(row,sort_keys=True,separators=(",",":"))+"\n").encode())
            out.flush()
            os.fsync(out.fileno())
        mark("START",sources=PINS,prefix=FIRST,script=sha(Path(__file__).read_bytes()))
        try:
            require(json.loads(read(HERE/"forecast01.jsonl",FIRST).splitlines()[-1])["event"]=="ERROR","prefix")
            for role in ROLES:
                current=describe(keys("S606",role))
                prior=describe(keys("S605",role))
                for tag,group in (("S606",current),("S605",prior)):
                    for name in sorted({k.split("/")[0] for k in group}):
                        items={k:x for k,x in group.items() if k.split("/")[0]==name}
                        mark("SCHEMA",role=role,origin=tag,policy=name,items=items)
                delta=compare(current,prior)
                mark("COMPARE",role=role,delta=delta)
                for k,v in delta.items():
                    if v["changes"] or v["null"]:
                        print(role,k,len(v["null"]),{x:pair for x,pair in v["changes"].items()
                          if x not in v["null"] or pair[1] is None or pair[1][0]=="null"})
            mark("PASS",verified=2*(548+56))
        except BaseException as e:
            mark("STOP",cause=repr(e))
            raise


if __name__=="__main__":
    run()
