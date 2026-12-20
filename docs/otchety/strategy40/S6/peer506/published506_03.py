"""Third peer comparison. Keep the 01 reader, primary decisions and strict signs unchanged."""
from datetime import datetime,timezone
import json
import os

from published506 import require,HERE,REV,SHA,BASE,PUB,NAMES,DOCS,N,COUNT,sha,pins,read_publication
from check506 import Check,power,describe,decisions,rows,one,calendar
from cash506 import adjustments,portfolios,compare_paths,allocated,recipients,dominance
from mass02 import mass
from prices03 import movement,shape

STOP2="dea24bc760f6fa15954f27479e2e93c90d6ec7ae41e7264f6448ba4a7ddfc3ea"
STOP="6a136defee50336e72fca0ff7af5ea7fd46339d79c7257c3804bcc716de22f69"
DIAG="01aa8ea6c99d24bfab954ae158247f43ca3d8138683c43365e6db26eb1af8607"


def code03():
    return dict(pins(),**{k:sha((HERE/k).read_bytes()) for k in (
        "published506_02.py","test_mass02.py","mass02.py","CORRECTION.md","mass_schema.py",
        "test_prices03.py","prices03.py","LEVELS.md","published506_03.py")})


def conditional(d,near):
    support,omitted=d["support"],d["exclusions"]
    require(len(support)==80 and len(omitted)==1640 and sum(r["required"] for r in support)==44,"coverage")
    require(len({(r["book"],r["part"]) for r in support})==80 and len(d["shapes"])==320,"support keys")
    for row in omitted:
        power(row)
    result=[]
    for r in support:
        avg=power(r)
        keys=dict(book=r["book"],part=r["part"])
        sizes=rows(d["attrition"],**keys)
        tags=rows(d["stages"],**keys)
        require(sum(x["n"] for x in tags if x["cause"]=="SAMPLE")==r["raw0_n"]+r["raw1_n"],"sample")
        group=rows(omitted,**keys)
        years=range(2015,2019) if r["part"]=="R1" else range(2019,2022)
        audit=mass(r,sizes,group,{i["ticker"] for i in d["units"]},set(map(str,years)))
        detail=[]
        for i in range(2):
            for weighted in (False,True):
                t=one(d["shapes"],side=i,weighted=weighted,**keys)
                n=r[("matched" if weighted else "raw")+str(i)+"_n"]
                shape(t,n,r["weight"] if weighted else n,avg[i],near)
                detail.append({k:t[k] for k in ("n","net","gap","before","holding")})
        result.append(dict(**keys,audit=audit,required=r["required"],weight=r["weight"],status=r["status"],shapes=detail,
            contrasts=[r[k] for k in ("contrast","sign","fresh","exact")],
            counts=[[r[tag+str(i)+"_"+k] for k in ("n","dates","tickers")]
                    for tag in ("raw","matched") for i in (0,1)],removed=describe(group)))
    return result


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
    code=code03()
    with (HERE/"result03.jsonl").open("xb") as file:
        def mark(event,**values):
            row=dict(event=event,calls=0,time=datetime.now(timezone.utc).isoformat(),**values)
            file.write((json.dumps(row,sort_keys=True,allow_nan=False)+"\n").encode())
            file.flush()
            os.fsync(file.fileno())
        mark("START",commit=REV,path=BASE+PUB,receipt=SHA,stop=[STOP,STOP2],diagnostic=DIAG,docs=DOCS,names=NAMES,code=code,N=N,count=COUNT)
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
            data,scope,files=read_publication()
            for item in details:
                require(files[item["key"]]==item["meta"],"header binding")
            mark("SEALED",files=files,scope=scope,rows=sum(map(len,data.values())))
            before=sha(json.dumps(data,sort_keys=True,allow_nan=False).encode())
            result=verify(data,mark)
            require(code==code03() and before==sha(json.dumps(data,sort_keys=True,allow_nan=False).encode()),"drift")
            mark("PASS",**result)
            print(result)
        except BaseException as e:
            mark("STOP",cause=repr(e)[:800])
            raise


if __name__=="__main__":
    run()
