"""Reconstruct the maximum inventory exclusively from the signed 07 metadata journal."""
from collections import Counter
import json

from schemas_s607 import HERE,PATHS,SIZES,SOURCES,ROLES,fingerprint,read,sha,require

SCHEMA="79fecabfbf7127715ef098635d3972d246485130131ef2a1a94241a630048ab7"
GENERATOR="143579325f0ea8ae0de6ead9a61601e1577898285d55e81a7cb22ed04642d679"
PRINTS={
    "author":("c9f1276d6e5f406b03b3884bd22ab4ac26fdb3a957ce3fd946acc903fbeff7a4",
              "ae8ff25fd82b6b50d25024bc9edc51344e5819d8af6b04728f8c7713abda20df"),
    "independent":("2d9d7e34c01a734f62a11f0931cfa4f382fa73b1944942d34ef5486c82ed5772",
                   "671fabd49712501d59b87ceb0b68e14dbc97e6d927b27f2832baa84f17f40074")}
CHANGES={"author":{"CTRL/null":17,"CTRL/double":54,"REF/null":33,"REF/double":18},
         "independent":{"CTRL/null":107,"REF/null":63}}


def apply(fields,current,edit):
    key=edit["key"]
    name=edit["name"]
    p,v,t=key.split("/")
    item=current[key]
    require(not item["rows"] and edit["sha"]==item["sha"] and edit["source_sha"]!=item["sha"]
            and p in ("CTRL","REF") and edit["old"] in ("double","null")
            and edit["kind"] not in ("null",edit["old"]),"edit provenance")
    if p=="CTRL":
        require(t!="events" and edit["source"]=="schemas06/S605/"+key,"CTRL edit")
    else:
        donor="Q/primary/"+t
        require(v=="primary" and t!="crossings" and edit["source"]=="S607/"+donor and
                current[donor]["rows"]>0 and current[donor]["sha"]==edit["source_sha"] and
                [name,edit["kind"],True] in current[donor]["fields"],"REF edit")
    idx,=[i for i,f in enumerate(fields[key]) if f[0]==name]
    require(fields[key][idx]==(name,edit["old"],True),"edit target")
    fields[key][idx]=(name,edit["kind"],True)


def reconstruct(role,current,check):
    fields={k:list(map(tuple,x["fields"])) for k,x in current.items()}
    require((check["before"],check["after"])==PRINTS[role] and
            fingerprint(fields)==check["before"],"input schema")
    require(Counter(k.split("/")[0] for k in current)=={p:SIZES.get(p,19) for p in PATHS}
            and len(current)==548,"inventory")
    require(Counter(k.split("/")[0] for k,x in current.items() if not x["rows"])==
            check["empty"]=={"CTRL":20,"REF":7},"empties")
    changes=check["edits"]
    require(Counter(e["key"].split("/")[0]+"/"+e["old"] for e in changes)==
            check["types"]==CHANGES[role],"movement")
    for edit in changes:
        apply(fields,current,edit)
    require(fingerprint(fields)==check["after"],"output schema")
    return fields


def headers(role):
    log=list(map(json.loads,read(HERE/"schemas01.jsonl",SCHEMA).splitlines()))
    first,last=log[0],log[-1]
    require(role in ROLES and first["event"]=="START" and first["sources"]==
            json.loads(json.dumps(SOURCES)) and first["script"]==GENERATOR and
            last["event"]=="PASS" and last["verified"]==1096 and
            all(r["calls"]==0 for r in log),"identity")
    expected=[(k,p) for k in ROLES for p in (*PATHS,"CHECK")]
    require([(r["role"],r.get("policy",r["event"])) for r in log[1:-1]]==expected,"order")
    current={}
    for rec in log[1:-1]:
        if rec["role"]==role and rec["event"]=="SCHEMA":
            for key,entry in rec["items"].items():
                require(key.split("/")[0]==rec["policy"] and key not in current,"key")
                current[key]=entry
    check,=[r for r in log if r["event"]=="CHECK" and r["role"]==role]
    return current,reconstruct(role,current,check)
