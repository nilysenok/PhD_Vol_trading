"""Public aggregate verification and four-dimensional fronts. No backtest dependencies."""
from decimal import Decimal as D
from pathlib import Path
from hashlib import sha256
import csv
import json
from check_totals import one,matching,total,WEIGHT,require,integer,Index,BOTH,PRIMARY
from check_totals02 import NAMES,audit

HERE=Path(__file__).resolve().parent
OLD="d47ac4e4f736808b7e1198e249c75ac9e209945815f7f69e3cbb53236ce8e1b7"
COLUMNS=dict(sh="sharpe_ew",year="dohodnost_pct",dd="prosadka_pct",days="dolya_pribylnyh_dnej_pct",
             w5="without_best5",measure="mera",exposure="ekspoziciya_pct")
TARGET=dict(sh=D("2.06"),year=D("3.70"),dd=D("-4.70"),days=D("61.4"))
GROUPS=dict(goals=list(TARGET),residual=["excess","k","dd","days"])
CENTERS=("A","B","C","E_A","E_B","E_C")
NUMBERS=(*COLUMNS,"excess","k")


def signed(path,pin):
    require(not path.is_symlink() and path.resolve()==path,"path")
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()==pin,path.name)
    return raw


def records(raw):
    return Index(csv.DictReader(raw.decode("utf8").splitlines()))


def published(pin):
    begin,end=map(json.loads,signed(HERE/"summary01.jsonl",pin).splitlines())
    require(begin["event"]=="START" and end["event"]=="SUCCESS" and begin["calls"]==end["calls"]==0 and
            len(end["files"])==39,"signed summaries")
    loaded={}
    for k,item in end["files"].items():
        require(k.isascii() and k.replace("_","").isalnum(),"name")
        loaded[k]=signed(HERE/"tables"/(k+".csv"),item["sha"])
    result={k:records(raw) for k,raw in loaded.items()}
    for k,rows in result.items():
        require(len(rows)==end["files"][k]["rows"],"table size")
    return result


def previous():
    raw=signed(HERE.parent/"study05"/"frontier.csv",OLD)
    result={}
    for r in records(raw):
        if r["group"]!="centers":
            continue
        name=r["name"]
        if name in PRIMARY:
            name="05-"+name
        require(name not in result and (name=="REF" or name not in NAMES),"past names")
        result[name]={k:D(r[k]) for k in NUMBERS}
    require(len(result)==25,"previous center count")
    return result


def dominates(x,y,fields):
    delta=[x[k]-y[k] for k in fields]
    return min(delta)>=0 and max(delta)>0


def coordinates(t,name):
    score=one(t["scores"],p=name,view="primary")
    cost=one(t["C"],i=NAMES.index(name),period="R")
    ranked=one(t["S"],i=NAMES.index(name),p=5)
    v={k:D(score[field]) for k,field in COLUMNS.items()}
    v.update(excess=D(cost["xs"])*WEIGHT,k=D(ranked["k"])*WEIGHT)
    return v


def frontier(t,past):
    pool=dict(past)
    for name in NAMES:
        v=coordinates(t,name)
        if name=="REF":
            require(v==pool[name],"REF changed")
        else:
            require(name not in pool,"name collision")
        pool[name]=v
    output=[]
    groups=(("centers",(*past,*CENTERS)),("paths",NAMES),("new",("REF",*CENTERS)))
    for group,names in groups:
        for name in names:
            v=pool[name]
            item=dict(group=group,name=name,**v)
            item.update({"minus_"+k:v[k]-target for k,target in TARGET.items()})
            for key,fields in GROUPS.items():
                item["above_"+key]=" ".join(k for k in names if dominates(pool[k],v,fields))
            output.append(item)
    return output


def screens(t):
    ref=one(t["scores"],p="CTRL",view="normalized_cut_fullraw")
    outcomes=[]
    for name in NAMES:
        m=one(t["scores"],p=name,view="primary")
        years=[y for y in range(2015,2022) if not m[str(y)] or D(m[str(y)])<=0]
        checks=dict(sh=D(m["sharpe_ew"])>=D("1.5"),years=not years,measure=D(m["mera"])<=D(ref["mera"]),
                    dd=D(m["prosadka_pct"])>=D(ref["prosadka_pct"]),w5=D(m["without_best5"])>=1)
        targets={k:D(m[COLUMNS[k]])>=v for k,v in TARGET.items()}
        record=dict(name=name,failed_years=" ".join(map(str,years)),
                    primary=" ".join(k for k,v in checks.items() if not v),
                    goals=" ".join(k for k,v in targets.items() if not v),failed_coverage=None,positive=None,
                    unstable=None,missing=None,stage="CONTROL")
        if name in CENTERS:
            case=matching(t["tests"],center=name[-1])
            row=case[0]
            record.update(failed_coverage=integer(row["missing"]),positive=sum(x["passed"]=="True" for x in case),
                          missing=sum(not x["passed"] for x in case),unstable=integer(row["unstable"]),
                          stage=row["stage"])
        outcomes.append(record)
    return outcomes


def save(name,rows):
    with (HERE/(name+".csv")).open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
