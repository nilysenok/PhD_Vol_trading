"""One audit of sealed synthetic Parquet metadata, without scanning record batches."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import io
import json
import os
import re
import sys

import pyarrow.parquet as pq

from fields_s607 import ARM

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[4]
KRUGI=PROJECT.parent/"PhD_Vol_trading_gl3v_diap/docs/plany/diap/krugi"
ROOT=PROJECT/"data/run/strategy40/S6/S607_matrix_01"
MATRIX="43a37c58f910cd4afb1412b02f3f43ca84191bfaf08656eb9776a42690255d10"
METHOD="b7b784981fdfb0fcf7abe9fe5930568e85804449d592b75ff44b73ac7f7fc24b"
AUDIT="f7356f3c644d8a5549da0f3133c28298c9b156f8d40f79baa330f92031caac86"
PRIOR="80b4a5c550914b49bad91b9e1c1bb284983e2240aa294184043075334c840175"
C118={"author":("c118_sides.py","f8db598c9630e428eef67c675f5d3b321c448ecc7293946bc0f55a61eb9b0628"),
      "independent":("c118_independent_source.py","c39dc6d081f056cc637d3ec3b6a5cbec70cd193d683a724aad4e23925f660329")}
CROSSES=dict(ticker="string",bar="int64",direction="int64",level="double",typical="double",
             weight="double",ready="bool",volume_ok="bool",qualified="bool")
ROLES=("author","independent")
EXTRA={"orders":{"first","stop","common_status"},"events":{"session"},
       "decisions":{"prior","submitted","sold","live_day"}}
SIZES={"CTRL":56,"REF":20,"source":10,"review":6}
PATHS=("source",*ARM,"review")
SOURCES=dict(matrix=MATRIX,audit=AUDIT,prior=PRIOR,crossings=C118,method=METHOD)


def require(ok,why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return sha256(data).hexdigest()


def read(path,digest):
    require(path.resolve(strict=True)==path and path.is_file() and path.stat().st_nlink==1,"location")
    data=path.read_bytes()
    require(sha(data)==digest,"digest")
    return data


def controls(role):
    lines=read(HERE.parent/"morning/schemas01.jsonl",PRIOR).splitlines()
    require(role in ROLES and json.loads(lines[0])["event"]=="START" and
            json.loads(lines[-1])["event"]=="PASS","control audit")
    out={}
    for tag in ("S606","S605"):
        record,=[r for r in map(json.loads,lines) if r["event"]=="SCHEMA" and r["role"]==role
                 and r["origin"]==tag and r["policy"]=="CTRL" and r["calls"]==0]
        group=record["items"]
        require(len(group)==56 and all(k.startswith("CTRL/") for k in group),"control identity")
        out[tag]=group
    require(out["S606"].keys()==out["S605"].keys(),"control drift")
    return out


def allowed():
    audit=list(map(json.loads,read(HERE/"pair_audit01.jsonl",AUDIT).splitlines()))
    require(audit[0]["event"]=="START" and audit[0]["waves"]["matrix_01"]==MATRIX
            and audit[0]["method"]==METHOD and audit[-1]==dict(event="PASS",ids=156,files=3666,calls=0),"audit")
    rows=list(map(json.loads,read(ROOT/"wave.jsonl",MATRIX).splitlines()))
    require(rows[0]["event"]=="START" and rows[0]["hash"]==METHOD and rows[-1]["event"]=="PASS"
            and rows[-1]["history"]==0 and rows[0]["kind"]=="matrix","matrix")
    return rows


def catalog(rows,role):
    bound,=[r for r in rows if r["event"]=="PUBLISHED" and r["role"]==role]
    names={x["start"]["attempt_id"]:x["start"]["name"] for x in rows
           if x["event"]=="CALL" and x["role"]==role}
    require(len(names)==26 and set(names.values())=={"S6-07:"+p for p in ARM},"attempts")
    out={}
    for name,digest in bound["inventory"].items():
        item=Path(name)
        if item.suffix!=".parquet":
            continue
        require(not item.is_absolute() and ".." not in item.parts and str(item)==name,"path")
        v=item.parent.name
        if v in ("source","review"):
            p,v=v,""
            require(item.parts[:-1]==(("selected","source") if p=="source" else ("review",)),"source")
        else:
            require(len(item.parts)==4 and item.parts[0]=="selected","view")
            prefix,code,token=item.parts[1].split("_")
            who=bytes.fromhex(code).decode()
            require(prefix=="id" and names[token]==who and re.fullmatch("[a-f0-9]{32}",token),"id")
            p=who.split(":")[1]
            require(p=="CTRL" or v=="primary","view key")
        key="/".join([p,v,item.stem])
        require(key not in out,"duplicate")
        out[key]=(ROOT/role/item,digest)
    require(Counter(k.split("/")[0] for k in out)=={p:SIZES.get(p,19) for p in PATHS}
            and len(out)==548,"inventory")
    return out


def headers(items):
    result={}
    for key,(path,h) in sorted(items.items()):
        raw=read(path,h)
        parquet=pq.ParquetFile(io.BytesIO(raw))
        fields=[(x.name,str(x.type),x.nullable) for x in parquet.schema_arrow]
        require(fields and len({f[0] for f in fields})==len(fields),"field names")
        result[key]=dict(sha=h,length=len(raw),rows=parquet.metadata.num_rows,fields=fields)
    return result


def declaration(role):
    name,h=C118[role]
    code=read(KRUGI/name,h)
    require(("'"+" ".join(CROSSES)+"'.split()").encode() in code,"C118 crossing names")
    return name,dict(sha=h,rows=1,fields=[(n,t,True) for n,t in CROSSES.items()])


def project(key,item,label,other):
    p,_,table=key.split("/")
    require(p in ("CTRL","REF"),"projection scope")
    cols=list(map(tuple,item["fields"]))
    donor=list(map(tuple,other["fields"]))
    if p=="CTRL" and table=="events":
        require(not item["rows"] and not other["rows"] and cols==donor and
                all(x[1]=="null" for x in cols),"event shape")
        return cols,[]
    require(other["rows"]>0 and (item["rows"] or item["sha"]!=other["sha"]),"donor")
    if p=="CTRL" or table=="crossings":
        require([x[0] for x in cols]==[x[0] for x in donor],"field order")
    target={x:(t,n) for x,t,n in donor}
    extras=EXTRA.get(table,set()) if p=="REF" else set()
    names={x[0] for x in cols}
    require(len(names)==len(cols) and len(target)==len(donor) and not names&extras
            and set(target)==names|extras,"projection names")
    fields,changes=[],[]
    for name,old,nullable in cols:
        kind,required=target[name]
        require(nullable==required and kind!="null","target")
        if old!=kind:
            require(item["rows"]==0 and old in ("null","double"),"nonempty change")
            changes.append(dict(name=name,old=old,kind=kind,key=key,sha=item["sha"],
                                source=label,source_sha=other["sha"]))
        fields.append((name,kind,nullable))
    return fields,changes


def resolve(role,current):
    previous=controls(role)
    prior=previous["S606"]
    require({k for k in current if k.startswith("CTRL/")}==set(prior),"CTRL keys")
    corrected,edits={},[]
    for key,item in current.items():
        p,v,t=key.split("/")
        fields=list(map(tuple,item["fields"]))
        changes=[]
        if p=="CTRL":
            original=prior[key]
            require(fields==list(map(tuple,original["fields"])) and bool(item["rows"])==bool(original["rows"]),
                    "CTRL 06 metadata "+key)
            if not item["rows"]:
                fields,changes=project(key,item,"schemas06/S605/"+key,previous["S605"][key])
        elif p=="REF" and not item["rows"]:
            if t=="crossings":
                label,other=declaration(role)
            else:
                q="Q/primary/"+t
                label,other="S607/"+q,current[q]
            fields,changes=project(key,item,label,other)
        elif p in ARM[2:]:
            require(fields==list(map(tuple,current["Q/primary/"+t]["fields"])),"policy drift "+key)
        require((p=="CTRL" and t=="events") or all(x[1]!="null" for x in fields),"unresolved "+key)
        corrected[key]=fields
        edits.extend(changes)
    return corrected,edits


def fingerprint(mapping):
    return sha(json.dumps(mapping,sort_keys=True,separators=(",",":")).encode())


def run():
    with (HERE/"schemas01.jsonl").open("xb") as out:
        def mark(event,**kw):
            row=dict(event=event,calls=0,time=datetime.now(timezone.utc).isoformat(),**kw)
            out.write((json.dumps(row,sort_keys=True,separators=(",",":"))+"\n").encode())
            out.flush()
            os.fsync(out.fileno())
        mark("START",sources=SOURCES,script=sha(Path(__file__).read_bytes()))
        try:
            rows=allowed()
            total=0
            for role in ROLES:
                items=catalog(rows,role)
                current=headers(items)
                total+=len(current)
                for p in PATHS:
                    group={k:v for k,v in current.items() if k.split("/")[0]==p}
                    mark("SCHEMA",role=role,policy=p,items=group)
                corrected,edits=resolve(role,current)
                empty=Counter(k.split("/")[0] for k,v in current.items() if not v["rows"])
                stats=Counter(c["key"].split("/")[0]+"/"+c["old"] for c in edits)
                before=fingerprint({k:v["fields"] for k,v in current.items()})
                after=fingerprint(corrected)
                mark("CHECK",role=role,before=before,after=after,edits=edits,empty=empty,types=stats)
                print(role,len(items),dict(empty),dict(stats),before,after)
            require(total==1096,"verified")
            mark("PASS",verified=total)
        except BaseException as e:
            mark("STOP",cause=repr(e))
            raise


if __name__=="__main__":
    require(len(sys.argv)==1,"S607 synthetic metadata only")
    run()
