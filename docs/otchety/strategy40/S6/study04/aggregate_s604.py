"""Recheck descriptive tables after publication. No callback, book or market input."""
from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path
import csv
import json

HERE=Path(__file__).resolve().parent
OLD="f84bbe581eb891783bb58c8f6176ac00c7682c5016b9fd9cf018e23a8c8cccd9"
NAMES="REF Q LO HA HI ZB HB BOX HC A B C E_Q E_HA E_HB E_HC E_A E_B E_C".split()
COLUMNS=dict(sh="sharpe_ew",year="dohodnost_pct",dd="prosadka_pct",days="dolya_pribylnyh_dnej_pct",
             w5="without_best5",measure="mera",exposure="ekspoziciya_pct")
TARGET=dict(sh=D("2.06"),year=D("3.70"),dd=D("-4.70"),days=D("61.4"))
GROUPS=dict(goals=list(TARGET),residual=["excess","k","dd","days"])
WEIGHT=D(100)/D(17)
CENTERS=dict(A="LO",B="HI",C="BOX")
ACTIVE=[*CENTERS,*NAMES[-3:]]
BOTH=("R1","R2")


def require(ok,message):
    if not ok:
        raise ValueError(message)


def csv_rows(file,pin):
    data=file.read_bytes()
    require(sha256(data).hexdigest()==pin,file.name)
    return list(csv.DictReader(data.decode().splitlines()))


def published():
    a,b=map(json.loads,(HERE/"summary01.jsonl").read_bytes().splitlines())
    require(a["event"]=="START" and b["event"]=="SUCCESS" and a["calls"]==b["calls"]==0 and
            len(b["files"])==29,"signed tables")
    result={}
    for name,obj in b["files"].items():
        require(name.replace("_","").isalnum(),"table path")
        rows=csv_rows(HERE/"tables"/(name+".csv"),obj["sha"])
        require(len(rows)==obj["rows"],"table size")
        result[name]=rows
    return result


def one(rows,**filters):
    x,=[r for r in rows if all(r[k]==str(v) for k,v in filters.items())]
    return x


def dominates(x,y,fields):
    delta=[x[k]-y[k] for k in fields]
    return min(delta)>=0 and max(delta)>0


def previous():
    raw=csv_rows(HERE.parent/"study03/frontier.csv",OLD)
    result={}
    for r in raw:
        if r["group"]!="centers":
            continue
        name=r["name"]
        if name in {"A","B","C"}:
            name="03-"+name
        result[name]={k:D(r[k]) for k in (*COLUMNS,"excess","k")}
    require(len(result)==16,"previous frontier")
    return result


def frontier(tables):
    pool=previous()
    old=list(pool)
    for i,name in enumerate(NAMES):
        m=one(tables["scores"],p=name,view="primary")
        cost=one(tables["C"],i=i,period="R")
        ranked=one(tables["S"],i=i,p=5)
        v={k:D(m[field]) for k,field in COLUMNS.items()}
        v.update(excess=D(cost["xs"])*WEIGHT,k=D(ranked["k"])*WEIGHT)
        if name=="REF":
            require(v==pool[name],"changed REF")
        pool[name]=v
    output=[]
    for group,names in (("centers",old+ACTIVE),("paths",NAMES),("day",NAMES[1:12]),
                        ("night",["REF",*NAMES[12:]])):
        for name in names:
            v=pool[name]
            item=dict(group=group,name=name,**v)
            item.update({"minus_"+k:v[k]-target for k,target in TARGET.items()})
            for key,fields in GROUPS.items():
                item["above_"+key]=" ".join(k for k in names if dominates(pool[k],v,fields))
            output.append(item)
    return output


def screens(tables):
    rows=tables["scores"]
    ref=one(rows,p="CTRL",view="normalized_cut_fullraw")
    outcomes=[]
    for name in NAMES:
        m=one(rows,p=name,view="primary")
        years=[int(y) for y in range(2015,2022) if not m[str(y)] or D(m[str(y)])<=0]
        checks=dict(sh=D(m["sharpe_ew"])>=D("1.5"),years=not years,measure=D(m["mera"])<=D(ref["mera"]),
                    dd=D(m["prosadka_pct"])>=D(ref["prosadka_pct"]),w5=D(m["without_best5"])>=1)
        targets={k:D(m[COLUMNS[k]])>=v for k,v in TARGET.items()}
        record=dict(name=name,failed_years=" ".join(map(str,years)),
                    primary=" ".join(k for k,p in checks.items() if not p),
                    goals=" ".join(k for k,p in targets.items() if not p),failed_coverage=None,positive=None,
                    stage="CONTROL")
        outcomes.append(record)
    for name in CENTERS:
        votes(tables,name,outcomes)
    return outcomes


def votes(tables,x,outcomes):
    def relevant(a):
        return a.removeprefix("E_") in {x,"H"+x} or (x=="B" and a=="W")
    group=[r for r in tables["support"] if relevant(r["center"])]
    require(len(group)==(72 if x=="B" else 60),"coverage shape")
    insufficient=[r for r in group if int(r["dates"])<20 or int(r["tickers"])<5]
    require(all((r in insufficient)==(r["status"]=="INSUFFICIENT") for r in group),"coverage flags")
    tests=[]
    for row in tables["pairs"]:
        if relevant(row["a"]):
            for field in ("X","K"):
                passed=row["pass_"+field]=="PASS"
                require(passed==(D(row["delta_"+field])>0),"contrast sign")
                tests.append(passed)
    for part in BOTH:
        for center in ([x,"W"] if x=="B" else [x]):
            m=one(tables["matched"],center=center,part=part,exclusion="all")
            require((m["sign"]=="")==(int(m["weight"])==0),"matched status")
            tests.append(bool(m["sign"]) and D(m["sign"])==1)
        for p in (x,"E_"+x):
            for mode in ("early","margin"):
                r=one(tables["direct"],p=p,part=part,test=mode,exclusion="all")
                tests.append(bool(r["sign"]) and D(r["sign"])==1)
            rec=one(tables["clean"],p=p,part=part)
            tests.extend(D(rec[k])==1 for k in ("positive","clean_positive"))
            if p==x:
                tests.append(D(rec["X_positive"])==1)
    require(len(tests)==(58 if x=="B" else 52),"money count")
    items=[one(outcomes,name=n) for n in (x,"E_"+x)]
    passed=all(tests) and not any(r["primary"] for r in items)
    verdict="INSUFFICIENT" if insufficient else "CONTINUE" if passed else "REJECT"
    for r in items:
        r.update(failed_coverage=len(insufficient),positive=sum(tests),stage=verdict)


def save(name,rows):
    with (HERE/(name+".csv")).open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    tables=published()
    f,g=frontier(tables),screens(tables)
    save("frontier",f)
    save("gates",g)
    print(len(f),len(g))
