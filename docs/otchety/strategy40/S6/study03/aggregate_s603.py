"""Recheck descriptive tables after publication. No callback, book or market input."""
from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path
import csv
import json

HERE=Path(__file__).resolve().parent
OLD="d537c612f19976abddb4616a28a9c907708e82f80f3891cc37ca0d1aae36ce73"
NAMES="REF ALL IN BOUNCE EARLY A UPPER B BASE EQ C".split()
COLUMNS=dict(sh="sharpe_ew",year="dohodnost_pct",dd="prosadka_pct",days="dolya_pribylnyh_dnej_pct",
             w5="without_best5",measure="mera",exposure="ekspoziciya_pct")
TARGET=dict(sh=D("2.06"),year=D("3.70"),dd=D("-4.70"),days=D("61.4"))
GROUPS=dict(goals=list(TARGET),residual=["excess","k","dd","days"])
WEIGHT=D(100)/D(17)
CENTERS=dict(A="EARLY",B="UPPER",C="BASE")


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
            len(b["files"])==25,"signed tables")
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
    raw=csv_rows(HERE.parent/"study02/frontier.csv",OLD)
    result={}
    for r in raw:
        if r["group"]!="centers":
            continue
        name=r["name"]
        if name in {"A","BT","BZ","C"}:
            name="02-"+name
        result[name]={k:D(r[k]) for k in (*COLUMNS,"excess","k")}
    require(len(result)==13,"previous frontier")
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
    for group,names in (("centers",old+list(CENTERS)),("paths",NAMES)):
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
        if name in CENTERS:
            subsets=[r for r in tables["support"] if r["center"]==name and r["mandatory"]=="True"]
            require(len(subsets)==(40 if name=="C" else 32),"coverage shape")
            bad=[r for r in subsets if int(r["dates"])<20 or int(r["tickers"])<5]
            require(all((r in bad)==(r["status"]=="INSUFFICIENT") for r in subsets),"coverage")
            money=[]
            for b in ["ALL","BOUNCE","REF",CENTERS[name]]+(["EQ"] if name=="C" else []):
                for part in ("R1","R2"):
                    pair=one(tables["pairs"],a=name,b=b,part=part)
                    for key in ("X","K"):
                        sign=D(pair["delta_"+key])>0
                        require(sign==(pair["pass_"+key]=="PASS"),"contrast")
                        money.append(sign)
            for part in ("R1","R2"):
                item=one(tables["matched"],center=name,part=part,exclusion="all")
                for tag in ("left","right"):
                    enough=int(item[tag+"_dates"])>=20 and int(item[tag+"_papers"])>=5
                    require(enough==(item[tag+"_enough"]=="True"),"matched coverage")
                    if not enough:
                        bad.append((name,part,tag))
                require((item["sign"]=="")==(int(item["weight"])==0),"support")
                money.append(bool(item["sign"]) and D(item["sign"])==1)
            require(len(money)==(22 if name=="C" else 18),"gate count")
            status="INSUFFICIENT" if bad else "CONTINUE" if all(checks.values()) and all(money) else "REJECT"
            record.update(failed_coverage=len(bad),positive=sum(money),stage=status)
        outcomes.append(record)
    return outcomes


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
