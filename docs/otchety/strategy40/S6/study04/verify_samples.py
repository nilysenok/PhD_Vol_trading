"""Read-only check of one sealed run of the three allowed synthetic cases."""
from io import BytesIO
from publish_s604 import HERE,parse_entry,checked_bytes,versions,sha,pd,match,require,ROLES,PATHS
from measure_s604 import artificial
from summary_s604 import demo


def verify():
    filename=HERE/"synthetic01.jsonl"
    raw=checked_bytes(filename)
    log=list(map(parse_entry,raw.splitlines()))
    require(log[0]==dict(event="START",code=versions(),calls=0) and log[-1]==dict(event="PASS",calls=0),"proof")
    case=["ROLE"]+["BEGIN","DONE"]*19+["SEALED"]
    require([e["event"] for e in log]==["START"]+(["FIXTURE"]+case*2+["MATCH"])*3+["PASS"],"sequence")
    stream=iter(log[1:-1])
    for name in ("cash_01","oracle_01","matrix_01"):
        require(next(stream)==dict(event="FIXTURE",label=name),"wave name")
        events=[]
        def check(action,**fields):
            rec=dict(event=action,**fields)
            require(rec==next(stream),"inner record")
            events.append(rec)
        sides=artificial(name,check)
        require([r["role"] for r in events if r["event"]=="ROLE" and r["signatures"]==216]==list(ROLES),
                "signed input scope")
        require([r["name"] for r in events if r["event"]=="BEGIN"]==list(PATHS)*2,"books")
        expected=next(stream)
        saved=[]
        for i,side in enumerate(sides):
            payload={k:t.to_parquet(index=False,compression="zstd") for k,t in side.items()}
            require(sum(map(len,payload.values()))==expected["bytes"][i]<231*1024**2,"size")
            saved.append({k:pd.read_parquet(BytesIO(v)) for k,v in payload.items()})
        actual=match(*saved)
        summary=demo(name,saved[0])
        require(actual==expected["details"] and summary==expected["summary"],"sample mismatch")
        sizes=dict(direct=528,matched=172,omissions=100,support=192,pairs=50,P=4617,composition=350,
                   S=57,C=152,V=375,clean=12,scores=23)
        require(len(actual)==12 and len(summary)==29 and all(summary[k]["rows"]==n for k,n in sizes.items()),
                "scope")
        print(name,sum(x["rows"] for x in actual.values()),sum(v["rows"] for v in summary.values()))
    require(log[0]["code"]==versions() and raw==checked_bytes(filename),"changed")
    return sha(raw)


if __name__=="__main__":
    print(verify())
