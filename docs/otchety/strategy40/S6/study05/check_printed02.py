"""One receipt for the approved review of published tables. No experiment folders."""
import json,sys,subprocess,hashlib,os
from pathlib import Path
import traceback

ROOT=Path(__file__).resolve().parent
PRIOR="e69f0e55af14a9c050b386edfcfdd06b1b7b44b20bebfff3ba7a6d6854e33be5"
PIN="8dc7bf12979bcfca3829e6db2b285bc22be2c6f600f699315683f9b394d94cee"
PREVIOUS="b6d6303078dcd0b07c687dc1727f15e420cda77861a165466c8f5c0abb8ccd39"
FILES="report_numbers.py report_exposure.py report_spread.py report_conflict.py aggregate_s605.py check_totals.py check_conditional.py matched_keys.py CHECK02.md UNITS.md".split()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def run():
    code={n:digest((ROOT/n).read_bytes()) for n in FILES+[Path(__file__).name]}
    with (ROOT/"audit02.jsonl").open("xb") as f:
        def emit(event,**fields):
            f.write((json.dumps(dict(calls=0,event=event,**fields),sort_keys=True)+"\n").encode())
            f.flush()
            os.fsync(f.fileno())
        emit("START",summary=PIN,old=PREVIOUS,prior=PRIOR,code=code,tables=30,version="98d87d9d3")
        try:
            from aggregate_s605 import published,frontier,screens,save,require
            from check_totals import audit
            from report_numbers import tables
            require(digest((ROOT/"audit01.jsonl").read_bytes())==PRIOR,"audit 01")
            require(code["report_exposure.py"]=="a055c47cce629b3550430bd1a2eb81076bd50a81aec8bfa8479103956088a0fb","print fix")
            for n in FILES:
                if n=="report_exposure.py":
                    continue
                if n.endswith(".py"):
                    prior=subprocess.check_output(["git","show","1df21b40c:docs/otchety/strategy40/S6/study05/"+n])
                    require(code[n]==digest(prior),"review code "+n)
            require(digest((ROOT/"summary01.jsonl").read_bytes())==PIN,"publication")
            data=published()
            require(sum(map(len,data.values()))==51186,"records")
            emit("VERIFIED",rows=sum(map(len,data.values())),tables=len(data))
            n,err=audit(data)
            emit("AUDIT",equalities=n,delta=str(err))
            require(digest((ROOT.parent/"study04/frontier.csv").read_bytes())==PREVIOUS,"frontier")
            rows=frontier(data)
            gates=screens(data)
            require(len(rows)==47 and len(gates)==18,"coverage")
            output=tables(data)
            emit("READY",printed={k:digest(x.encode()) for k,x in output.items()})
            save("frontier",rows)
            save("gates",gates)
            emit("PASS",front=digest((ROOT/"frontier.csv").read_bytes()),gates=digest((ROOT/"gates.csv").read_bytes()))
            print(n,err,len(rows),len(gates),len(output))
        except BaseException as e:
            emit("ERROR",message=repr(e),traceback=traceback.format_exc())
            raise


if __name__=="__main__":
    run()
