"""Read only the 27 approved public summaries at a fixed commit. No source prices or new calls."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
HEAD="2d4f77518dffc1ef32b1a328104c0a27deb2fda4"
ROOT="docs/otchety/strategy40/S5/report01/published_R_01"
PIN="d90e3e1b40ce9b1d851a8e21cc98a2d9fc4217dec1ece313462981dca6f55248"
READ={"composition","funnel","known_market","moves","opportunity","rights","support","units","ticker_year"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok,why):
    if not ok:
        raise ValueError(why)


def git(k=""):
    require(k.isidentifier() or k=="","name")
    path=ROOT+("/"+k if k else "")+".jsonl"
    return subprocess.check_output(["git","show",HEAD+":"+path],cwd=HERE)


def get():
    blob=git()
    require(sha(blob)==PIN,"commit")
    start,end=map(json.loads,blob.splitlines())
    require(start["event"]=="START" and start["scope"]["mode"]=="R" and start["scope"]["N"]==20608 and
            start["scope"]["advance"] is False and end["event"]=="SUCCESS" and end["calls"]==0 and
            len(end["files"])==27 and end["used"]==2828186,"source")
    result={}
    for k,item in end["files"].items():
        raw=git(k)
        require(sha(raw)==item["sha"] and len(raw)==item["bytes"],"digest "+k)
        if k not in READ:
            continue
        lines=iter(map(json.loads,raw.splitlines()))
        h=next(lines)
        result[k]=h,list(lines)
    require(set(result)==READ,"coverage")
    return result


def frames(data):
    import pandas as pd
    result={}
    for k,(h,groups) in data.items():
        rows=[r for group in groups for r in group]
        require(len(rows)==h["rows"] and all(len(r)==len(h["columns"]) for r in rows),k)
        result[k]=pd.DataFrame(rows,columns=h["columns"])
    return result


def summarize(data):
    tables=frames(data)
    for k,d in tables.items():
        print(k,d.book.unique() if "book" in d else "-")
        if k=="funnel":
            print(d.pivot(index=["part","reason"],columns="book",values="n").to_string())
        if k=="opportunity":
            print(d[(d.book.isin(["B","C","BP","CQ","CM"]))].to_string(index=False))
        if k=="ticker_year":
            t=d.groupby("book")[["buy","active"]].sum()
            t["keys"]=d[d.buy>0].groupby("book").size()
            print(t)
        if k=="composition":
            print(d[["book","combined","alone"]].drop_duplicates().to_string(index=False))
    return dict(parsed=sorted(data))


def run(num):
    require(num.isascii() and len(num)==2 and num.isdecimal(),"number")
    with (HERE/("review"+num+".jsonl")).open("xb") as file:
        def emit(event,**fields):
            file.write((json.dumps(dict(event=event,calls=0,**fields),sort_keys=True)+"\n").encode())
            file.flush()
            os.fsync(file.fileno())
        emit("START",public=PIN,commit=HEAD,code=sha(Path(__file__).read_bytes()),tables=sorted(READ))
        try:
            emit("SUCCESS",**summarize(get()))
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise


if __name__=="__main__":
    run(sys.argv[1])
