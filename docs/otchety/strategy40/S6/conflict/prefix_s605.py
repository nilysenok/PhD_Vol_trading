"""Read-only inventory of a single stopped synthetic publication. No market data or callbacks."""
import os
from collections import Counter
import json
from pathlib import Path
from quota_s605 import CAP,META,TEMP,HERE,PRIOR,checked_bytes,sha,regular,require
from c131_budget import CLEAN

STOP="2e7823f80e2a9ef4c44dcf37a0376f7ef2a9d57bcd0198e67672e891fde94441"
ROOT=TEMP/"s605-load01-q7m8gir_"/"author"


def lines(name,h):
    data=checked_bytes(HERE/name)
    require(sha(data)==h,name)
    return list(map(json.loads,data.splitlines()))


def audit():
    events=lines("crash01.jsonl",STOP)
    require([e["event"] for e in events]==["START","FIT","ROOT","LOAD_START","STOP","ERROR"],"events")
    require(events[2]["path"]==str(ROOT.parent) and events[4]["role"]=="author","root")
    ref=lines("forecast01.jsonl",PRIOR)[1]
    require(ref["role"]=="author" and ref["files"]==397,"forecast rows")
    require(ROOT.resolve()==ROOT and set(ROOT.parent.iterdir())=={ROOT},"dedicated tree")
    entries=ref["entries"]
    expected={"boot.jsonl","emergency.bin","probe.bin","clone.bin","service.bin","load.csv",
              "selected","selected/START.json","selected/lifecycle.jsonl"}
    remaining=Counter()
    hashes=[]
    inodes=set()
    files=list(ROOT.rglob("*"))
    parts=len(files)-len(expected)
    require(0<parts<len(entries),"partial tree")
    approved=expected|{f"selected/{i:03}.parquet" for i in range(parts)}
    require({str(p.relative_to(ROOT)) for p in files}==approved,"file set")
    for p in sorted(files):
        name=str(p.relative_to(ROOT))
        if name=="selected":
            require(p.is_dir() and not p.is_symlink(),"selected")
            hashes.append((name,None,None))
            continue
        st=regular(p)
        key=st.st_dev,st.st_ino
        require(key not in inodes,"inode")
        inodes.add(key)
        payload=checked_bytes(p)
        size=len(payload)
        digest=sha(payload)
        remaining["logical"]+=size
        if name=="emergency.bin":
            require(payload==CLEAN and st.st_blocks*512>=len(CLEAN),"slot")
            continue
        hashes.append((name,size,digest))
        if name in ("probe.bin","clone.bin"):
            require(payload==bytes(range(256))*256,"probe")
        if p.suffix==".parquet":
            e=entries[int(p.stem)]
            require(e["sha"]==digest and e["logical"]==size,"file "+name)
            group="original" if e["clone"] is None else "patch" if e["charge"]>META else "copy"
            remaining[group]+=1
            remaining[group+"_bytes"]+=size
            remaining[group+"_blocks"]+=512*st.st_blocks
            remaining[group+"_est"]+=e["charge"]
    require(sha(json.dumps(sorted(hashes),separators=(",",":")).encode())==events[4]["prefix"],"content prefix")
    require(remaining["logical"]==events[4]["logical"],"total length")
    return dict(remaining,parquet=parts,files=len(inodes),last=entries[parts-1]["key"],
                last_cost=entries[parts-1]["charge"],budget=CAP,over=events[4]["charged"]-CAP,
                extra=events[4]["charged"]-events[4]["estimate"],
                outstanding=sum(e["charge"] for e in entries[parts:]))


def main():
    with (HERE/"prefix01.jsonl").open("xb") as file:
        def emit(event,**values):
            file.write((json.dumps(dict(event=event,calls=0,**values),sort_keys=True)+"\n").encode())
            file.flush()
            os.fsync(file.fileno())
        emit("START",code=sha(checked_bytes(Path(__file__))),attempt=STOP,plan=PRIOR)
        try:
            result=audit()
        except BaseException as e:
            emit("ERROR",message=repr(e))
            raise
        emit("VERIFIED",**result)
        print(result)


if __name__=="__main__":
    main()
