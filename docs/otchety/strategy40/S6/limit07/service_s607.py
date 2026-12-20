"""Signed mechanical controls of the 07 role. Never read a trading book or family.json."""
import json
import re
from hashlib import sha256
from deadlines_s607 import MAX,DAY,require

ROLES=("author","independent")
PROOF="ff2cb9e933b46cf95e9d3bc697df7220cd772dea1e7a6f7800b0b7c4e471d122"
POSITIVE="d31f8c26ec0544072f327fed067906beb382ff584844e15ff20adb41d4f394b2"
DEMO="764b58d3354d93e81cd9be15a54001fd247eebe9a014d02d6a639e746a1e231c"
IDS=["S6-07:"+p for p in ["CTRL","REF",*DAY,*("E_"+p for p in DAY)]]
CAP=3*1024**3


def sha(raw):
    return sha256(raw).hexdigest()


def digest(x):
    require(type(x) is str and re.fullmatch("[a-f0-9]{64}",x),"unknown SHA")
    return x


def packed(x):
    return (json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def unique(items):
    require(len(dict(items))==len(items),"duplicate key")
    return dict(items)


def finite(v):
    raise ValueError("nonfinite metadata")


def parse(raw):
    return json.loads(raw,object_pairs_hook=unique,parse_constant=finite)


def receipt(raw):
    require(raw.endswith(b"\n"),"incomplete journal")
    return list(map(parse,raw.splitlines()))


def demo(raw):
    require(sha(raw)==POSITIVE,"known positive audit")
    a,b,c,z=receipt(raw)
    require([e["event"] for e in (a,b,c,z)]==["START","TABLE","TABLE","PASS"]
            and all(e["calls"]==0 for e in (a,b,c,z)),"positive journal")
    require(a["check"]==PROOF and a["demo"]==DEMO and a["columns"]=="review/holds.parquet"
            and z["total"]==3094 and z["distinct"]["n"]==102,"positive scope")
    require((b["role"],c["role"])==ROLES,"role order")
    return {e["role"]:(digest(e["run"]),digest(e["sha"])) for e in (b,c)}


def expected(role,release,author):
    independent=role=="independent"
    require(role in ROLES and (author is not None)==independent,"role")
    if independent:
        digest(author)
    before={"S5":9795,"S6":11313 if independent else 11287,"N":21108 if independent else 21082}
    return dict(round="S6-07:v1",decision="GO",role=role,attempt="01",calls=26,
                out="data/run/strategy40/S6/S607_"+role+"_01",cutoff="2021-12-30",before=before,
                proof_sha256=PROOF,release_sha256=digest(release),author_run_sha256=author,limit=CAP,reserve=CAP)


def run_info(raw,role,kind,run,go=None,release=None,author=None):
    require(sha(raw)==digest(run) and role in ROLES and kind in ("positive","R"),"run scope")
    seq=receipt(raw)
    require([e["event"] for e in seq]==["START","BOOT"]+["CALL"]*26+["PUBLISHED","SUCCESS"] and
            seq[0]["kind"]==kind and all(e["role"]==role for e in seq),"publication order")
    grant=seq[0]["grant"]
    require(grant["role"]==role and grant["synthetic"] is (kind=="positive"),"role mode")
    if kind=="R":
        require(grant["go"]==digest(go) and grant["proof"]=="check_s607_01.jsonl" and
                packed(grant["approval"])==packed(expected(role,release,author)),"bound approval")
    else:
        require(grant["kind"]=="positive" and go is release is author is None,"test only")
    pub=seq[-2]
    inv=pub["inventory"]
    require(len(inv)==613 and all(digest(x) for x in inv.values()),"inventory")
    require(digest(pub["review"])==inv["review/SUCCESS.json"],"review reference")
    digest(pub["bound"])
    starts=[e["start"] for e in seq[2:-2]]
    require([s["name"] for s in starts]==IDS and all(
        s["status"]=="START" and s["role"]==role and s["inputs"]==pub["bound"] and
        s["run_id"]==seq[1]["run"] and re.fullmatch("[0-9a-f]{32}",s["attempt_id"]) for s in starts)
        and len({s["attempt_id"] for s in starts})==26,"26 START")
    return pub


def metadata(raw,pub,role,kind,prior=None):
    require(sha(raw)==pub["review"],"metadata digest")
    body=parse(raw)
    require(body["role"]==role and body["kind"]==kind and body["inputs"]==pub["bound"],"bound review")
    entries=body["files"]
    require(set(entries)=={"rights","ranks","panels","support","holds","charges"},"six declarations")
    for name,e in entries.items():
        require(pub["inventory"]["review/"+name+".parquet"]==digest(e["sha"])
                and type(e["rows"]) is int and e["rows"]>=0,"review declaration")
    n=entries["holds"]["rows"]
    require(0<n<=MAX and n==entries["charges"]["rows"] and 2*n==entries["ranks"]["rows"],"population")
    if kind=="positive":
        require(n==3094 and entries["holds"]["sha"]==digest(prior),"positive pin")
    return entries["holds"]["sha"],n
