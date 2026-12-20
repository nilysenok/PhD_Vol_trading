"""Reconcile 44 in-memory publications without access to the underlying runs."""
from collections import Counter
from itertools import product
from math import fsum
import audit_s507 as a
from model_s507 import PARTS,MAIN,BOOKS,COLUMNS,check,index,natural,real,same
from exact_s507 import read_means
from peer6_delivery_s507 import COUNT
from peer6_matrix02_s507 import adapt
from peer6_stage_s507 import decisions,condition

OUTCOMES=("REJECT","INSUFFICIENT","UNSTABLE","POSITIVE")


def adjustments(data,annual,days):
    for k in ("adjustment","maxT"):
        for r in data[k]:
            extra=k=="adjustment"
            check(natural(r["N" if extra else "attempts"])==COUNT and
                  real(r["search" if extra else "guard"])==1,"full search correction")
            if extra:
                b=natural(r["binary"])
                check(b==19 and (1<<(b-1))<20*COUNT<=1<<b,"binary threshold")
    a.masks(data["maxT"],data["adjustment"],annual,days,COUNT)
    return [[k[x] for x in ("book","masks","n","nmax","raw","maxT","holm","search","binary")]
            for k in data["adjustment"]]


def cases(data,book,part):
    tests={}
    for tab in ("support","exclusions"):
        for x in data[tab]:
            if x["part"]!=part or not x["required"] or x["book"][:-2]!=book:
                continue
            key=x["label"]
            if tab=="exclusions":
                if x["excluded"] not in set(map(str,PARTS[part])):
                    continue
                key+="/"+x["excluded"]
            check(key not in tests,"repeated mandatory key")
            tests[key]=x
    return tests


def stage_outcome(r,t,clock,changes):
    p,part=r["book"],r["part"]
    control=("E_" if p.startswith("E_") else "")+MAIN[p[-1]]
    check(r["control"]==control and len(t)==r["eligible"]+r["year_eligible"],"control and tests")
    failure={"underpowered":{k for k,q in t.items() if q["status"]!="SUPPORTED"},
             "unstable":{k for k,q in t.items() if q["weight"] and not q["agreement"]},
             "rejected":{k for k,q in t.items() if q["status"]=="SUPPORTED" and q["sign"]<=0}}
    for field,tags in failure.items():
        labels=r[field].split(",") if r[field] else []
        check(type(r[field]) is str and len(labels)==len(tags) and set(labels)==tags,"labels "+field)
    old=changes[p,control,part]
    for k in ("net","xs","k","clean","gross"):
        same(r["x" if k=="xs" else k],old[k],"primary "+k)
    missing=set(r["no_fills"].split(",")) if r["no_fills"] else set()
    for col,name in (("primary",control),("evening","E_REF")):
        eligible=(col=="primary" or p.startswith("E_")) and not {p,name}&missing
        check(r[col] is (condition(changes[p,name,part]) if eligible else None),"eligible "+col)
    day=clock[p[-1],part]
    n=natural(day["n"])
    ok=real(day["net"])>0 and real(day["x"])>0 if n else None
    check(natural(r["day_fills"])==n and r["day"] is ok,"day status")
    result=("REJECT" if r["failed"] or failure["rejected"] or ok is False else
            "INSUFFICIENT" if missing or failure["underpowered"] else
            "UNSTABLE" if failure["unstable"] else "POSITIVE")
    check(r["decision"]==result,"combined decision")
    return [p,part,result,n,ok,r["money"],r["primary"],r["evening"],r["no_fills"],r["failed"],
            len(failure["underpowered"]),len(failure["unstable"]),len(failure["rejected"])]


def verdicts(data,changes,clock):
    stages=decisions(data,changes,clock)
    checked=[stage_outcome(row,cases(data,p,t),clock,changes) for (p,t),row in sorted(stages.items())]
    merged={}
    for p in MAIN:
        modes=[stages[name,part] for name,part in product([p,"E_"+p],PARTS)]
        worst=min((x["decision"] for x in modes),key=OUTCOMES.index)
        check(all(x["combined_status"]==worst for x in modes),"joint status")
        merged[p]=worst
    return checked,merged


def coverage(data,names):
    proof=a.conditional(data,names)
    complete={(r["book"],r["part"]):r for r in data["complete"]}
    tests=[]
    for r in data["support"]:
        p,t=r["book"],r["part"]
        c=complete[p,t]
        means=read_means(r)
        vals=[float(v[0])*10000 for v in means] if means else [None,None]
        tests.append([p,t,r["required"],r["status"],r["weight"],r["matched0_dates"],r["matched1_dates"],
                      r["matched0_tickers"],r["matched1_tickers"],r["sign"],r["fresh"],r["exact"],
                      c["weight"],c["status"],c["sign"],*vals,r["contrast"]])
    check(len(tests)==len(proof)==80,"coverage grid")
    counts={tab:dict(Counter(r["status"] for r in data[tab])) for tab in ("support","complete","exclusions")}
    return dict(counts=counts,signs=tests)


def money(data,clock,dates,changes,exchanges):
    a.paths(data["path"],data["timing"])
    wanted=a.reserves(data["reserve"])
    for p,t in product(BOOKS[1:],PARTS):
        check(wanted[p,t]==natural(clock[p,t]["n"]),"purchases in part")
    sizes=[]
    for p in ("E_REF","A","B","C","E_A","E_B","E_C"):
        for t in a.PERIODS:
            r=dates[p,t]
            q=[clock[p,i] for i in (PARTS if t=="R" else [t])]
            amount=fsum(x["k"] for x in q)
            a.amount(r)
            sizes.append([p,t,r["buy"],r["net"]+r["fee"],r["fee"],r["rf"],r["net"],r["xs"],r["exp"],amount])
    diffs=[]
    for left,right in sorted(a.pairings()[0]):
        for part in a.PERIODS:
            c=changes[left,right,part]
            e=exchanges[left,right,part,"financial"]
            diffs.append([left,right,part,c["gross"],-c["fee"],c["net"],c["xs"],c["k"],c["clean"],
                          *[e[k]/17 if e[k] is not None else None for k in
                            ("frequency","quality","same_net","same_x")]])
    return sizes,diffs


def split(rows,clock,changes):
    groups=a.groupby(rows,["book","part","kind"])
    check(set(groups)<={k for k in product(BOOKS[1:],PARTS,("DAY","NIGHT"))},"entry groups")
    def amount(p,t,kind,col):
        return fsum(real(r[col]) for r in groups[p,t,kind])
    for p,t in product(BOOKS[1:],PARTS):
        row=clock[p,t]
        for kind in ("DAY","NIGHT"):
            for z in groups[p,t,kind]:
                natural(z["n"])
                same(z["gross"]-z["fee"],z["net"],"component net")
                same(z["net"]-z["removed"],z["k"],"component rank")
        for k,name in (("n","n"),("net","entry_net"),("k","k"),("removed","entry_out")):
            same(amount(p,t,"DAY",k)+amount(p,t,"NIGHT",k),row[name],"component sum "+k)
    result=[]
    for p,t in product(("E_A","E_B","E_C"),PARTS):
        def difference(k):
            day=amount(p,t,"DAY",k)
            night=amount(p,t,"NIGHT",k)-amount("E_REF",t,"NIGHT",k)
            return day,night
        r=changes[p,"E_REF",t]
        same(fsum(difference("net")),r["entry_net"],"evening by purchase")
        same(fsum(difference("k")),r["k"],"remaining evening")
        result.append([p,t,*[v for k in ("n","gross","fee","net","k") for v in difference(k)],
                       r["net"]-r["entry_net"]])
    return result


def review(input_rows):
    check(set(input_rows)==COLUMNS,"all files")
    data=adapt(input_rows)
    scores={r["book"]:r for r in data["scores"]}
    check(len(data["scores"])==26 and set(scores)==set(BOOKS),"score universe")
    front=a.fronts(data["fronts"],scores)
    totals,clock=a.clocks(data,scores)
    names,dates,annual=a.calendars(data,totals)
    masks=adjustments(data,annual,dates)
    changes=a.differences(data,totals,clock)
    exchanges=a.exchange(data["exchange"],changes)
    sizes,diffs=money(data,clock,totals,changes,exchanges)
    evening=split(data["components"],clock,changes)
    contrasts=coverage(data,names)
    stages,combined=verdicts(data,changes,clock)
    keys=("book","sh","annual","dd","days","measure","w5","exposure","trades")
    coords=[[r[k] for k in keys] for r in data["scores"]]
    return dict(dates=dates,front=[k for k,x in front.items() if not x],points=coords,masks=masks,
                sizes=sizes,comparisons=diffs,evening=evening,contrasts=contrasts,stages=stages,combined=combined,
                exchanges=len(exchanges),differences=len(changes))
