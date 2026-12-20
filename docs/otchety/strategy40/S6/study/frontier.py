"""Descriptive update from published R texts and aggregate CSV. Never opens a market."""
from pathlib import Path
import csv
from decimal import Decimal as D
import sys
import json
from hashlib import sha256

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"S5"))
from review126128 import stats,COLUMNS,dominates

TARGET=dict(sh=D("2.06"),year=D("3.70"),dd=D("-4.70"),days=D("61.4"))
GROUPS=dict(goals=list(TARGET),residual=["excess","k","dd","days"])
WEIGHT=D(100)/D(17)


def rows(folder,k):
    raw=(folder/"tables"/(k+".csv")).read_bytes()
    receipt=json.loads((folder/"summary01.jsonl").read_bytes().splitlines()[-1])
    if receipt["event"]!="SUCCESS" or sha256(raw).hexdigest()!=receipt["files"][k]["sha"]:
        raise ValueError(k)
    return list(csv.DictReader(raw.decode().splitlines()))


def select(records,**filters):
    row,=[r for r in records if all(r[k]==v for k,v in filters.items())]
    return row


def metrics(data,name):
    x=select(data,p=name,view="primary")
    return {k:D(x[field]) for k,field in COLUMNS.items()}


def build():
    current=rows(HERE,"scores")
    cash=rows(HERE,"C")
    top=rows(HERE,"S")
    pool={}
    for i,name in enumerate(("REF","N","RA","A","UB","B","HC","C")):
        cost=select(cash,i=str(i),period="R")
        ranked=select(top,i=str(i),p="5")
        pool[name]=dict(metrics(current,name),excess=D(cost["xs"])*WEIGHT,k=D(ranked["k"])*WEIGHT)
    for n in (126,128):
        ref=stats(n,"REF118-S6")
        if not all(abs(pool["REF"][k]-ref[k])<=D(".00051") for k in pool["REF"]):
            raise ValueError("changed reference")
        for i in range(1,4 if n==126 else 2):
            pool[f"{n}-{i}"]=stats(n,f"S6-{i}")
    old=HERE.parent/"market"
    x=select(rows(old,"amount"),p="T",r="R",route="ALL",state="ALL")
    pool["131-T"]=dict(metrics(rows(old,"scores"),"T"),excess=D(x["x"])*WEIGHT,k=D(x["k"])*WEIGHT)
    scenarios={"centers":["REF","126-1","126-2","126-3","128-1","131-T","A","B","C"],
               "paths":["REF","N","RA","A","UB","B","HC","C"]}
    output=[]
    for group,names in scenarios.items():
        for name in names:
            v=pool[name]
            item=dict(group=group,name=name,**{k:v[k] for k in pool["REF"]})
            item.update({"minus_"+k:v[k]-target for k,target in TARGET.items()})
            for key,fields in GROUPS.items():
                item["above_"+key]=" ".join(k for k in names if dominates(pool[k],v,fields))
            output.append(item)
    return output


if __name__=="__main__":
    result=build()
    with (HERE/"frontier.csv").open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(result[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    for line in result:
        print(line["group"],line["name"],line["above_goals"],"/",line["above_residual"])
