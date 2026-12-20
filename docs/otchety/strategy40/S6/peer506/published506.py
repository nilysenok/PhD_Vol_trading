"""One fixed Git publication and four static documents. No market data or trade calls."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import os
import re
import subprocess

HERE=Path(__file__).resolve().parent
BASE="docs/otchety/strategy40/S5/"
PUB="report06/published506_R_01"
REV="324236e1c83dce2d3b17e249c33138901a63e0d3"
SHA="f8685f5ecf8946270e1685211fc70c88d5f53dd54cbc14baeb8df53e96a05d0a"
DOCS={
    "report06/FORMAT.md":("186254496","92f84e571e874d743bef5a920e6aa8321008d7817ad544e6f7a6f5f1f31e0183"),
    "strict06/UNITS.md":("186254496","dc4d9fdf229344ae7a167c8e436e6fa97a1ff32c3efb3fb535050aa682a855f5"),
    "release06/METHOD.md":("186254496","4e7900a96b0ef49e988a0a3242eddaa9ecaab399debd573815d2c95b95211ab7"),
    "audit06/UNITS.md":("303ff0761","46213f1759c98b38b439154596d87a545218c52ad0abe8e6450fbb6888d30713")}
COUNT="539d77f1667ad8106d43af9d34198725fb844ffce8153231df0b9b30b8b01bd3"
METHOD="0028f062a923a95c33f588f3309c4e34b93573912c5628f7714ff7e576738f99"
TRIAL="b3f8228ebe5fe99784fa840ae865a18ccf38526c289f5ef229bf6106d3c6f6c3"
N=20978
NAMES=tuple(("adjustment attrition barriers clock components composition dd delay differences "
             "dividends exclusions fronts funds funnel gap hours intersections loss_pairs maxT moves "
             "opportunity path reserve rights risk scores season shapes slices stage stages support "
             "tail ticker_year timing trades units windows").split())
LIMIT=16*1024**2
CODE=("published506.py","check506.py","cash506.py","test_published506.py","PROTOCOL.md",
      "matrix_checks.py","matrix_source.py")


def require(ok,where):
    if not ok:
        raise ValueError(where)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pins():
    return {f:sha((HERE/f).read_bytes()) for f in CODE}


def decode(raw):
    def pairs(xs):
        require(len(xs)==len(dict(xs)),"duplicate key")
        return dict(xs)
    def finite(x):
        v=float(x)
        require(math.isfinite(v),"nonfinite")
        return v
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=finite,parse_float=finite)


def git(rev,path):
    require((path in DOCS and rev==DOCS[path][0]) or (rev==REV and
        (path==PUB+".jsonl" or path in {PUB+"/"+k+".jsonl" for k in NAMES})),"scope")
    raw=subprocess.check_output(["git","cat-file","blob",rev+":"+BASE+path],cwd=HERE)
    require(0<len(raw)<LIMIT,"file size")
    return raw


def receipt(first,last):
    s=first["scope"]
    require(first["event"]=="START" and last["event"]=="SUCCESS" and first["calls"]==last["calls"]==0,"journal")
    require((s["round"],s["trial"],s["mode"],s["decision"],s["N"],s["calls"])==
            ("S506","01","R","GO",N,0),"decision")
    require((s["method"],s["test"],s["count"])==(METHOD,TRIAL,COUNT),"binding")
    require(all(re.fullmatch("[0-9a-f]{64}",s[k]) for k in ("grant","audit")),"permissions")
    require(last["graph"]=="AGREE" and last["coordinates"]==last["edge_changes"]==0,"graph")
    require(set(last["files"])==set(NAMES) and len(NAMES)==38 and
            0<last["charged"]<=LIMIT,"inventory")


def unpack(buf,meta):
    require(len(buf)==meta["bytes"] and sha(buf)==meta["sha"],"signature")
    lines=buf.splitlines()
    require(1<=len(lines)<=500,"line limit")
    header,*chunks=map(decode,lines)
    cols=header["columns"]
    require(isinstance(cols,list) and len(set(cols))==len(cols) and all(type(k)==str for k in cols),"columns")
    out=[]
    for page in chunks:
        require(type(page)==list,"page")
        for r in page:
            require(type(r)==list and len(r)==len(cols),"width")
            out.append(dict(zip(cols,r)))
    require(len(out)==header["rows"]==meta["rows"],"height")
    return out


def read_publication():
    for path,(rev,pin) in DOCS.items():
        require(sha(git(rev,path))==pin,path)
    raw=git(REV,PUB+".jsonl")
    require(sha(raw)==SHA,"release")
    a,b=map(decode,raw.splitlines())
    receipt(a,b)
    blobs={k:git(REV,PUB+"/"+k+".jsonl") for k in NAMES}
    for k,item in blobs.items():
        require(sha(item)==b["files"][k]["sha"] and len(item)==b["files"][k]["bytes"],k)
    require(sum(map(len,blobs.values()))<=LIMIT,"size")
    data={k:unpack(item,b["files"][k]) for k,item in blobs.items()}
    require(sum(map(len,data.values()))==23531,"aggregate count")
    return data,a["scope"],b["files"]


def run():
    from check506 import verify
    code=pins()
    with (HERE/"result01.jsonl").open("xb") as file:
        def mark(event,**values):
            row=dict(event=event,calls=0,time=datetime.now(timezone.utc).isoformat(),**values)
            file.write((json.dumps(row,sort_keys=True,allow_nan=False)+"\n").encode())
            file.flush()
            os.fsync(file.fileno())
        mark("START",commit=REV,path=BASE+PUB,receipt=SHA,docs=DOCS,names=NAMES,code=code,N=N,count=COUNT)
        try:
            data,scope,files=read_publication()
            mark("SEALED",files=files,scope=scope,rows=sum(map(len,data.values())))
            before=sha(json.dumps(data,sort_keys=True,allow_nan=False).encode())
            result=verify(data,mark)
            require(code==pins() and before==sha(json.dumps(data,sort_keys=True,allow_nan=False).encode()),"drift")
            mark("PASS",**result)
            print(result)
        except BaseException as e:
            mark("STOP",cause=repr(e)[:800])
            raise


if __name__=="__main__":
    run()
