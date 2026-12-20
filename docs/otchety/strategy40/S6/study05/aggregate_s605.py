"""Recheck descriptive tables after publication. No callback, book or market input."""
from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path
import csv
import json

HERE=Path(__file__).resolve().parent
OLD="b6d6303078dcd0b07c687dc1727f15e420cda77861a165466c8f5c0abb8ccd39"
NAMES="REF ALL AU AD AJ AF A BU BJ BF B CM CX CY CF CG CS C".split()
COLUMNS=dict(sh="sharpe_ew",year="dohodnost_pct",dd="prosadka_pct",days="dolya_pribylnyh_dnej_pct",
             w5="without_best5",measure="mera",exposure="ekspoziciya_pct")
TARGET=dict(sh=D("2.06"),year=D("3.70"),dd=D("-4.70"),days=D("61.4"))
GROUPS=dict(goals=list(TARGET),residual=["excess","k","dd","days"])
WEIGHT=D(100)/D(17)
CENTERS={"A":"AU AD AJ AF ALL REF","B":"BU BJ BF ALL REF","C":"CM CX CY CF CG CS ALL REF"}
MATCH={"A":("AJ","AF"),"B":("BF",),"C":("CF","CG","CS"),"CG":("CF",)}
ADDITIONAL="AJ/AU AJ/AD BF/BU BF/BJ CF/CM CF/CX CF/CY CG/CF CS/CF".split()
PAIRS=[(a,b) for a,line in CENTERS.items() for b in line.split()]
EXTRA=[tuple(v.split("/")) for v in ADDITIONAL]
ACTIVE=list(CENTERS)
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
            len(b["files"])==30,"signed tables")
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
    raw=csv_rows(HERE.parent/"study04/frontier.csv",OLD)
    result={}
    for r in raw:
        if r["group"]!="centers":
            continue
        name=r["name"]
        if name in {"A","B","C","E_A","E_B","E_C"}:
            name="04-"+name
        result[name]={k:D(r[k]) for k in (*COLUMNS,"excess","k")}
    require(len(result)==22,"previous frontier")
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
        require(name=="REF" or name not in old,"historical name collision")
        pool[name]=v
    output=[]
    for group,names in (("centers",old+ACTIVE),("paths",NAMES),("new",["REF",*ACTIVE])):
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
    group=[r for r in tables["support"] if r["center"]==x and r["mandatory"]=="True"]
    require(len(group)==dict(A=64,B=52,C=84)[x],"mandatory groups")
    bad=[r for r in group if int(r["dates"])<20 or int(r["tickers"])<5]
    votes=[]
    for part in BOTH:
        for b in CENTERS[x].split():
            row=one(tables["pairs"],a=x,b=b,part=part)
            for k in ("X","K"):
                votes.append(D(row["delta_"+k])>0)
                require(votes[-1]==(row["pass_"+k]=="PASS"),"contrast")
        for b in MATCH[x]:
            test=one(tables["sensitivity"],a=x,b=b,part=part,skip="all")
            votes.append(D(test["original_sign"])==1 if test["original_sign"] else None)
        days=one(tables["days"],p=x,field="part",key=part)
        votes.extend(D(days[k])>0 for k in ("net","xs"))
    require(len(votes)==dict(A=32,B=26,C=42)[x],"votes")
    r=one(outcomes,name=x)
    changed=any(z["stable"]=="False" and z["a"]==x and z["skip"]=="all" for z in tables["sensitivity"])
    complete=all(votes) and not r["primary"]
    verdict="INSUFFICIENT" if bad else "CONTINUE" if complete else "REJECT"
    for row in outcomes:
        row.setdefault("unstable",None)
        row.setdefault("missing",None)
    r.update(failed_coverage=len(bad),positive=votes.count(True),stage=verdict,
             unstable=changed,missing=votes.count(None))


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
