"""Review of the two allowed artificial reports only."""
import hashlib
import json
import os
from pathlib import Path
import sys
import pandas as pd
from check503 import audit
from support503 import require

HOME=Path(__file__).resolve().parent
TEMP=HOME.parents[4]/"data/run/strategy40/S5"
SYNTH=dict(cash="47ae68646b01993ed1c507aa9015a96d9cb063fe90cc75f82dcfd7b7a255a357",
           positive="8a53c00f8e83a3c74b591bb0b459c0ce0811847970b9e1e3fe4ecd1a5c7107a3")
NAMES=set(("slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units dividends "
           "scores risk moves differences composition windows orders crossing record intersections season delay "
           "support exclusions funnel maxT search stage margins dominance").split())


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def code():
    return {k:digest((HOME/k).read_bytes()) for k in ("check503.py","cash503.py","paths503.py",
            "support503.py","fake503.py")}


def unpack(buf,sha,read,mode,attempts):
    require(digest(buf)==sha,"receipt")
    start,end=map(json.loads,buf.splitlines())
    require(start["event"]=="START" and end["event"]=="SUCCESS" and start["calls"]==end["calls"]==0 and
            start["scope"]["mode"]==mode and start["scope"]["N"]==attempts and
            end["graph"]=="AGREE" and set(end["files"])==NAMES,"scope")
    tables={}
    for k,item in sorted(end["files"].items()):
        raw=read(k)
        require(len(raw)==item["bytes"] and digest(raw)==item["sha"],"signature "+k)
        header,*pages=map(json.loads,raw.splitlines())
        rows=[r for page in pages for r in page]
        cols=header["columns"]
        require(header["rows"]==len(rows)==item["rows"] and len(cols)==len(set(cols)) and
                all(len(r)==len(cols) for r in rows),"shape "+k)
        tables[k]=pd.DataFrame(rows,columns=cols)
    return tables


def extract(mode):
    require(mode in SYNTH, "synthetic only")
    base=TEMP/("published503_"+mode+"_01")
    def raw(p):
        require(p.is_file() and p.resolve()==p and p.stat().st_size<=16*1024**2,"synthetic file")
        return p.read_bytes()
    buf=raw(base.with_suffix(".jsonl"))
    return unpack(buf,SYNTH[mode],lambda k:raw(base/(k+".jsonl")),mode,None)


def write(f,event,**fields):
    f.write((json.dumps(dict(event=event,calls=0,**fields),allow_nan=False,sort_keys=True)+"\n").encode())
    f.flush()
    os.fsync(f.fileno())


def main(num):
    require(len(num)==2 and num.isascii() and num.isdecimal(),"attempt")
    pins=code()
    with (HOME/("toy"+num+".jsonl")).open("xb") as f:
        write(f,"START",pins=pins,synthetic=SYNTH,keys=sorted(NAMES))
        try:
            for mode in SYNTH:
                t=extract(mode)
                result=audit(t,None)
                out=dict(tables=len(t),rows=sum(map(len,t.values())),checks=result["numeric"],
                         peak=result["peak"],front=result["front"],mode=mode)
                write(f,"VERIFIED",**out)
                print(out)
            require(pins==code(),"drift")
        except BaseException as e:
            write(f,"ERROR",error=repr(e)[:400],mode=mode)
            raise
        write(f,"SUCCESS")


if __name__=="__main__":
    main(*sys.argv[1:])
