"""One-shot review of verified Git tables. Expected digest and commit are granted separately."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
OLD="d47ac4e4f736808b7e1198e249c75ac9e209945815f7f69e3cbb53236ce8e1b7"
FILES="""aggregate_s606.py audit_fields.py check_totals.py check_totals02.py report_numbers.py report_path.py
report_risk.py report_cells.py test_print_s606.py test_report_s606.py check_printed.py UNITS.md HEADERS.md LABELS.md""".split()


def need(ok,name):
    if not ok:
        raise ValueError(name)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def signatures():
    return {k:digest((ROOT/k).read_bytes()) for k in FILES}


def gate(commit,pin):
    need(9<=len(commit)<=40 and len(pin)==64 and all(k in '0123456789abcdef' for k in commit+pin),"identifiers")


def git_table(commit,name):
    need(name.replace("_","").isascii() and name.replace("_","").isalnum(),"name")
    path="docs/otchety/strategy40/S6/study06/tables/"+name+".csv"
    return subprocess.check_output(["git","show",commit+":"+path],cwd=ROOT)


def main(commit,pin):
    gate(commit,pin)
    code=signatures()
    with (ROOT/"audit01.jsonl").open("xb") as f:
        def emit(event,**fields):
            f.write((json.dumps(dict(calls=0,event=event,**fields),sort_keys=True)+"\n").encode())
            f.flush()
            os.fsync(f.fileno())
        emit("START",summary=pin,old=OLD,code=code,tables=39,version=commit)
        now=time.monotonic()
        try:
            from aggregate_s606 import signed,published,previous,frontier,screens,save,audit
            from audit_fields import extra
            from report_numbers import tables
            proof=signed(ROOT/"summary01.jsonl",pin)
            start,success=map(json.loads,proof.splitlines())
            need(start["event"]=="START" and success["event"]=="SUCCESS" and
                 start["calls"]==success["calls"]==0 and len(success["files"])==39,"release")
            for k,entry in success["files"].items():
                need(digest(git_table(commit,k))==entry["sha"],"commit "+k)
            data=published(pin)
            rows=sum(map(len,data.values()))
            emit("VERIFIED",rows=rows,tables=len(data))
            n,err=audit(data)
            n2,err2=extra(data)
            emit("AUDIT",equalities=n,delta=str(err),additional=n2,error=str(err2))
            signed(ROOT.parent/"study05/frontier.csv",OLD)
            frows,grows=frontier(data,previous()),screens(data)
            need(len(frows)==63 and len(grows)==25,"frontier coverage")
            printed=tables(data)
            need(len(printed)==35 and signatures()==code,"presentation")
            emit("READY",printed={k:digest(x.encode()) for k,x in printed.items()})
            save("frontier",frows)
            save("gates",grows)
            emit("PASS",front=digest((ROOT/"frontier.csv").read_bytes()),
                 gates=digest((ROOT/"gates.csv").read_bytes()),seconds=time.monotonic()-now)
            print("PASS",rows,n,n2,err,err2,len(printed),len(frows),len(grows))
        except BaseException as exc:
            emit("ERROR",message=repr(exc),traceback=traceback.format_exc())
            raise


if __name__=="__main__":
    main(*sys.argv[1:])
