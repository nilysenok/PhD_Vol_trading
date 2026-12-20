"""Read only the 31 approved public summaries at a fixed commit. No source prices or new calls."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
HEAD="cdc758c3b25020b8917eebc96006247a57fae53c"
ROOT="docs/otchety/strategy40/S5/report02/published502_R_01"
PIN="eedf5cc33bf02463af9e0a56c72748c7c202bbc274fd46013f92440ac8b51f33"
READ=set("availability clock composition dd delay differences dividends exclusions funds funnel hours intersections loss_pairs margins maxT moves opportunity previous rights risk scores search season slices stage support tail ticker_year trades units votes".split())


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
    require(start["event"]=="START" and start["scope"]["mode"]=="R" and start["scope"]["N"]==20672 and
            start["scope"]["round"]=="S502" and end["event"]=="SUCCESS" and end["calls"]==0 and
            len(end["files"])==31 and end["used"]==3817472,"source")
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


def subset(f,name):
    return f.loc[f.book==name].drop(columns=["book"]).reset_index(drop=True)


def summarize(data):
    from testsums import audit
    result=audit(frames(data),require)
    print(result)
    return result


def run(num):
    require(num.isascii() and len(num)==2 and num.isdecimal(),"number")
    with (HERE/("review"+num+".jsonl")).open("xb") as file:
        def emit(event,**fields):
            file.write((json.dumps(dict(event=event,calls=0,**fields),sort_keys=True)+"\n").encode())
            file.flush()
            os.fsync(file.fileno())
        emit("START",public=PIN,commit=HEAD,code=sha(Path(__file__).read_bytes()),arithmetic=sha((HERE/"testsums.py").read_bytes()),tables=sorted(READ))
        try:
            emit("SUCCESS",**summarize(get()))
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise


if __name__=="__main__":
    run(sys.argv[1])
