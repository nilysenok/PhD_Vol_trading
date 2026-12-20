"""Estimate only, with declared field types for empty scheduled tables. Preserve 01."""
from collections import Counter
import json
import os
from pathlib import Path
import resource
import sys
import time

from load_s606 import (CASE,CAP,OTHER,EXPECTED,PATHS,TEMP,ROLES,VIEWS,BLOCK,META,RAW,STD,HERE,
                         C118,CROSSES,KRUGI,checked_bytes,require,source,limit,confirm_ctrl,
                         confirm_rights,read,sha,journal,plan,patch_bytes,serialize,signature as initial)
from schemas_s606 import FIRST,PINS

META_PIN="80b4a5c550914b49bad91b9e1c1bb284983e2240aa294184043075334c840175"
EXTRA={"orders":{"first","stop","common_status"},"events":{"session"},
       "decisions":{"prior","submitted","sold","live_day"}}
CHANGES={"author":{("CTRL","null"):17,("CTRL","double"):54,("REF","null"):42,("REF","double"):18},
         "independent":{("CTRL","null"):107,("REF","null"):72}}
SIZE={"CTRL":56,"REF":20,"source":10,"review":6}


def headers(role):
    log=list(map(json.loads,read(HERE/"schemas01.jsonl",META_PIN).splitlines()))
    require(log[0]["event"]=="START" and log[0]["sources"]==PINS and log[0]["prefix"]==FIRST and
            log[-1]["event"]=="PASS" and log[-1]["verified"]==1208 and all(x["calls"]==0 for x in log),"audit")
    require(log[0]["script"]==sha(checked_bytes(HERE/"schemas_s606.py")) and
            json.loads(read(HERE/"forecast01.jsonl",FIRST).splitlines()[-1])["event"]=="ERROR","sealed 01")
    out={}
    for tag in PINS:
        group={}
        for rec in log:
            if rec["event"]!="SCHEMA" or rec["role"]!=role or rec["origin"]!=tag:
                continue
            for key,obj in rec["items"].items():
                require(key.split("/")[0]==rec["policy"] and key not in group,"table identity")
                group[key]=obj
        require(len(group)==(548 if tag=="S606" else 56),"headers")
        out[tag]=group
    return out["S606"],out["S605"]


def resolve_one(tag,original,donor,role):
    p,v,t=tag
    cols=list(map(tuple,original["fields"]))
    require(len(cols)==len({x[0] for x in cols}) and p in ("CTRL","REF"),"field identity")
    if p=="CTRL" and t=="events":
        require(not limit(*tag) and original["rows"]==donor["rows"]==0
                and donor["fields"]==original["fields"] and all(x[1]=="null" for x in cols),"public events")
        return cols,[]
    if p=="REF" and t=="crossings":
        file,h=C118[role]
        raw=read(KRUGI/file,h)
        require(original["rows"]==0 and [x[0] for x in cols]==list(CROSSES)
                and ("'"+' '.join(CROSSES)+"'.split()").encode() in raw,"crossings")
        donor=dict(fields=[(x,y,True) for x,y in CROSSES.items()],sha=h,rows=1)
        source_name=file
    else:
        source_name="S605/"+"/".join(tag) if p=="CTRL" else "S606/Q/"+v+"/"+t
    donor_fields=[tuple(x) for x in donor["fields"]]
    require(donor["rows"]>0,"empty donor")
    if original["rows"]==0:
        require(original["sha"]!=donor["sha"],"donor signature")
    if p=="CTRL":
        require([x[0] for x in cols]==[x[0] for x in donor_fields],"order")
    target={x:(ty,allowed) for x,ty,allowed in donor_fields}
    names={x[0] for x in cols}
    extra=EXTRA.get(t,set()) if p=="REF" else set()
    require(len(target)==len(donor_fields) and set(target)==names|extra and not names&extra,"projection")
    fields,changes=[],[]
    for name,old,allowed in cols:
        kind,nullable=target[name]
        require(nullable==allowed and kind!="null","incompatible target")
        if kind!=old:
            require(original["rows"]==0 and old in ("null","double"),"nonempty change")
            changes.append(dict(key="/".join(tag),name=name,sha=original["sha"],source=source_name,
                                source_sha=donor["sha"],old=old,kind=kind))
        fields.append((name,kind,allowed))
    return fields,changes


def schemes(role):
    current,prior=headers(role)
    require(set(prior)=={k for k in current if k.startswith("CTRL/")},"control key")
    items={}
    changed=[]
    for key,obj in current.items():
        tag=tuple(key.split("/"))
        p,v,t=tag
        require(len(tag)==3 and p in PATHS and obj["rows"]<=limit(*tag),"shape")
        fields=list(map(tuple,obj["fields"]))
        if p=="CTRL" or p=="REF" and not obj["rows"]:
            candidate=prior[key] if p=="CTRL" else current.get("Q/primary/"+t)
            fields,edits=resolve_one(tag,obj,candidate,role)
            changed.extend(edits)
        require(not limit(*tag) or all(ty!="null" for _,ty,_ in fields),"unresolved type")
        items[tag]=fields
    require(Counter((z["key"].split("/")[0],z["old"]) for z in changed)==CHANGES[role],"substitutions")
    require(Counter(p for p,_,_ in items)=={k:SIZE.get(k,19) for k in PATHS} and
            sum(limit(*tag) for tag in items)==238173662,"limits")
    return current,items,changed


def inventory(role,emit=None):
    current,items,changed=schemes(role)
    root,summary=source(CASE)
    paths={}
    for f in (root/role).rglob("*.parquet"):
        p=f.parent.name
        v=""
        if p not in ("source","review"):
            v=p
            p=bytes.fromhex(f.parent.parent.name.split("_")[1]).decode().split(":")[1]
        item=current["/".join([p,v,f.stem])]
        require(len(read(f,item["sha"]))==item["length"],"file")
        if p!="CTRL":
            paths[p,f.stem]=f
    confirm_ctrl(role,items.items())
    confirm_rights(paths,summary["opportunities"])
    if emit:
        def fingerprint(y):
            return sha(json.dumps(sorted(y),separators=(",",":")).encode())
        emit("SCHEMA",role=role,before=fingerprint([(tuple(k.split("/")),v["fields"]) for k,v in current.items()]),
             after=fingerprint(items.items()),resolved=changed)
    return sorted(items.items(),key=lambda z:(PATHS.index(z[0][0]),(VIEWS+("",)).index(z[0][1]),z[0][2]))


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
    extra=[Path(__file__),HERE/"LIMITS02.md",HERE/"test_headers.py",HERE/"schemas_s606.py",
           HERE/"forecast01.jsonl",HERE/"schemas01.jsonl"]
    return dict(parent=initial(),second={p.name:sha(checked_bytes(p.resolve())) for p in extra})


def run(dest):
    require(dest==HERE/"forecast02.jsonl","S6 proof")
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
