"""One independently authorized aggregate review at an immutable Git revision."""
import json
import re
import subprocess
import sys

from check503 import audit
from fake503 import code, digest, HOME, NAMES, unpack, write
from support503 import require

ROOT="docs/otchety/strategy40/S5/report03/published503_R_01"
METHOD="42bf8ecc445e83f389cfa64a675b5cb494cbf279edfb6fac3ce086013663a2d7"
TRIAL="9bc52db72970dc09d19628449dd66e82a94e1147986de0a732056bd2a1e45058"
N=20744


def setup():
    require(digest((HOME/"PROTOCOL.md").read_bytes())==METHOD,"method")
    expected=(HOME/"toy01.jsonl").read_bytes()
    require(digest(expected)==TRIAL,"test")
    header,*body,last=map(json.loads,expected.splitlines())
    pins=code()
    require(header["pins"]==pins and header["keys"]==sorted(NAMES) and last["event"]=="SUCCESS" and
            [r["mode"] for r in body]==["cash","positive"],"trials")
    return dict(pins,reader=digest((HOME/"published503.py").read_bytes()))


def read(commit,key=None):
    require(re.fullmatch("[a-f0-9]{40}",commit) and (key is None or key in NAMES),"path")
    name=ROOT+("/"+key if key else "")+".jsonl"
    raw=subprocess.check_output(["git","cat-file","blob",commit+":"+name],cwd=HOME)
    require(0<len(raw)<16*1024**2,"size")
    return raw


def receipt(buf,sha,count):
    require(digest(buf)==sha,"publication")
    start,end=map(json.loads,buf.splitlines())
    q=start["scope"]
    require(q["mode"]=="R" and q["round"]=="S503" and q["trial"]=="01" and q["N"]==N and
            q["count"]==count and q["calls"]==0 and q["decision"]=="GO","scope")
    require(end["graph"]=="AGREE" and set(end["files"])==NAMES and end["used"]<16*1024**2,"aggregate keys")


def run():
    # Populated once, only after the external reviewer accepts the published summaries.
    act=json.loads((HOME/"public503.json").read_bytes())
    require(set(act)=={"commit","sha","count","attempt"} and re.fullmatch("[0-9]{2}",act["attempt"])
            and re.fullmatch("[a-f0-9]{40}",act["commit"]) and
            all(re.fullmatch("[a-f0-9]{64}",act[k]) for k in ("sha","count")), "act")
    commit=act["commit"]
    pins=setup()
    target=HOME/("result"+act["attempt"]+".jsonl")
    with target.open("xb") as f:
        write(f,"START",source=act,code=pins,method=METHOD,proof=TRIAL,tables=sorted(NAMES))
        try:
            buf=read(commit)
            receipt(buf,act["sha"],act["count"])
            tables=unpack(buf,act["sha"],lambda k:read(commit,k),"R",N)
            result=audit(tables,N)
            require(pins==setup(),"code drift")
            require(act==json.loads((HOME/"public503.json").read_bytes()),"act drift")
            # Validate output types before starting the final write.
            json.dumps(result,allow_nan=False)
        except BaseException as e:
            write(f,"ERROR",message=repr(e)[:600])
            raise
        write(f,"SUCCESS",rows=sum(map(len,tables.values())),**result)
    print("SUCCESS",digest(target.read_bytes()),result["numeric"],result["peak"])


if __name__=="__main__":
    require(len(sys.argv)==1,"fixed invocation")
    run()
