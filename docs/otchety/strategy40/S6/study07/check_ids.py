import datetime,hashlib,os,json,re,sys
from pathlib import Path
src,dst=Path(sys.argv[1]),Path(sys.argv[2])
check_dir=src.parent/"trajectory"
check=sys.argv[3]
waves=dict(zip(("cash","oracle","matrix"),["905b3c2c1ab24789cadf0995c120c7e7a73f3f841d039a06e16d9ff94c831cda","402ed7331405649ca16476759768e7d74388800c80f8f88ce3c683f111d61135","43a37c58f910cd4afb1412b02f3f43ca84191bfaf08656eb9776a42690255d10"]))
def read(path,h):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=h:
        raise ValueError("SHA "+path.name)
    return list(map(json.loads,data.splitlines()))
def verify(b,reason):
    if not b:
        raise ValueError(reason)
with (src/"check_ids01.jsonl").open("xb") as f:
    def emit(event,**items):
        f.write((json.dumps(dict(event=event,calls=0,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**items),sort_keys=True)+"\n").encode())
        f.flush()
        os.fsync(f.fileno())
    emit("START",check=check,waves=waves,script=sys.argv[4])
    try:
        verify(hashlib.sha256((src/"check_ids.py").read_bytes()).hexdigest()==sys.argv[4],"script")
        obs=set()
        def add(group,ids,n):
            verify(len(ids)==len(set(ids))==n and all(re.fullmatch("[a-f0-9]{32}",x) for x in ids) and not obs.intersection(ids),"collision or missing ID in "+group)
            obs.update(ids)
            emit("VERIFIED",group=group,n=n,union=len(obs),sha=hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest())
        for k,h in waves.items():
            rows=read(dst/("S607_"+k+"_01")/"wave.jsonl",h)
            verify(rows[0]["event"]=="START" and rows[-1]["event"]=="PASS" and rows[0]["kind"]==k and rows[0]["history"]==0 and rows[-1]["history"]==0,"wave")
            items=[r for r in rows if r["event"]=="CALL"]
            verify([r["role"] for r in items]==["author"]*26+["independent"]*26,"call order")
            add(k,[r["start"]["attempt_id"] for r in items],52)
        rows=read(check_dir/"check_s607_01.jsonl",check)
        verify(rows[0]["event"]=="START" and rows[0]["history"]==0 and rows[-1]["event"]=="PASS","proof")
        items=[r for r in rows if r["event"]=="PAIR"]
        verify([r["kind"] for r in items]==["cash","positive"],"pair order")
        for r in items:
            verify(r["files"]==1226 and r["starts"]==52,"coverage")
            add("check_"+r["kind"],r["ids"],52)
        verify(len(obs)==260,"ID count")
        emit("PASS",unique=len(obs),previous=156,fresh=104,files=2452)
    except BaseException as e:
        emit("ERROR",error=repr(e))
        raise
