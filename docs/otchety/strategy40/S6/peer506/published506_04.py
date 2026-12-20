"""Fourth peer comparison. Keep all prior decisions. Distinguish the unit reference."""
from datetime import datetime,timezone
import json
import os

from published506 import require,HERE,REV,SHA,BASE,PUB,NAMES,DOCS,N,COUNT,sha,pins,read_publication
from check506 import Check,describe,decisions,rows,calendar
from cash506 import adjustments,compare_paths,allocated,recipients,dominance
from published506_03 import conditional,code03,DIAG,STOP,STOP2
from prices03 import movement
from fees04 import portfolios

STOP3="a29da3ed79ef539059a0a0898d75fd5d7155df3435a57e57556356e5fb775417"


def code04():
    return dict(code03(),**{k:sha((HERE/k).read_bytes()) for k in (
        "published506_04.py","fees04.py","test_fees04.py","FEES.md")})


def verify(d,mark):
    near=Check()
    masks=adjustments(d,near)
    mark("MASKS",tests=masks)
    dates=calendar(d)
    require(sum(r[0] for r in dates)==31042,"dates")
    contrasts=conditional(d,near)
    mark("CONDITIONS",ready=dates,support=describe(d["support"]),required=describe(rows(d["support"],required=True)),
         removals=describe(d["exclusions"]),items=contrasts,flow=d["funnel"])
    for row in d["path"]:
        movement(row,near,"path")
    mark("PRICES",checks=near.n,maximum=near.maximum)
    cash=portfolios(d,near)
    mark("BOOKS",checks=near.n,maximum=near.maximum)
    pairs=compare_paths(d,cash,near)
    mark("PAIRS",checks=near.n,maximum=near.maximum)
    totals={k:v for (k,p),v in cash.items() if p=="R"}
    mark("MONEY",totals=totals,tests=decisions(d,cash,pairs,near),reserve=allocated(d,near),
         controls={"~".join((a,b)):v for (a,b,p),v in pairs.items() if p=="R"})
    mark("DISTRIBUTION",axes=recipients(d,pairs),movements=[x for x in d["path"] if
         x["book"] in {"A","B","C","TA","BY","TC","E_A","E_B","E_C"}])
    graph=dominance(d,near)
    mark("GRAPH",**graph)
    return dict(equalities=near.n,maximum=near.maximum,books=len(totals),pairs=len(pairs),edges=graph["edges"])


def run():
    code=code04()
    with (HERE/"result04.jsonl").open("xb") as file:
        def mark(event,**values):
            row=dict(event=event,calls=0,time=datetime.now(timezone.utc).isoformat(),**values)
            file.write((json.dumps(row,sort_keys=True,allow_nan=False)+"\n").encode())
            file.flush()
            os.fsync(file.fileno())
        mark("START",commit=REV,path=BASE+PUB,receipt=SHA,stop=[STOP,STOP2,STOP3],diagnostic=DIAG,docs=DOCS,names=NAMES,code=code,N=N,count=COUNT)
        try:
            prior=(HERE/"result01.jsonl").read_bytes()
            audit=(HERE/"mass_schema01.jsonl").read_bytes()
            require(sha(prior)==STOP and sha(audit)==DIAG,"prefixes")
            start,*rest=map(json.loads,prior.splitlines())
            require(rest[-1]["event"]=="STOP" and start["code"]==pins(),"first check")
            header,*details,last=map(json.loads,audit.splitlines())
            require(last["event"]=="PASS" and header["receipt"]==SHA,"headers")
            second=(HERE/"result02.jsonl").read_bytes()
            require(sha(second)==STOP2,"previous checksum")
            prior_start,*prior_rows=map(json.loads,second.splitlines())
            require(prior_rows[-1]["event"]=="STOP" and
                    all(code[name]==h for name,h in prior_start["code"].items()),"second code")
            third=(HERE/"result03.jsonl").read_bytes()
            require(sha(third)==STOP3,"third checksum")
            prior_start,*prior_rows=map(json.loads,third.splitlines())
            require(prior_rows[-1]["event"]=="STOP" and prior_start["code"]==code03(),"third code")
            data,scope,files=read_publication()
            for item in details:
                require(files[item["key"]]==item["meta"],"header binding")
            mark("SEALED",files=files,scope=scope,rows=sum(map(len,data.values())))
            before=sha(json.dumps(data,sort_keys=True,allow_nan=False).encode())
            result=verify(data,mark)
            require(code==code04() and before==sha(json.dumps(data,sort_keys=True,allow_nan=False).encode()),"drift")
            mark("PASS",**result)
            print(result)
        except BaseException as e:
            mark("STOP",cause=repr(e)[:800])
            raise


if __name__=="__main__":
    run()
