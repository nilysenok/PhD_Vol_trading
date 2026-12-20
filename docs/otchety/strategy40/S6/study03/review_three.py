"""Reconcile the first three S6 rounds from their published R aggregates only."""
from decimal import Decimal as D
from pathlib import Path
from hashlib import sha256
import csv
import json
import sys

from aggregate_s603 import (HERE,COLUMNS,GROUPS,TARGET,WEIGHT,dominates,require,one,csv_rows)

SIX=HERE.parent
SUMMARIES=(
    "1ad0796daa5de7d5a08c948b952ab30efd95b20624a37a14fbd937d22ed09000",
    "bed00ea0952a77476ede35f2e60336e19ef79aacf10f870ff934ee2cc5de623d",
    "327a856c44fd848b7f5ecb7cd8ac5d8655371db808c079a09eb1a702285bbb95")
FRONTS=(
    "328342b0c111d055634c36649fad5979144366889769c71fdb17b287257684ba",
    "d537c612f19976abddb4616a28a9c907708e82f80f3891cc37ca0d1aae36ce73",
    "f84bbe581eb891783bb58c8f6176ac00c7682c5016b9fd9cf018e23a8c8cccd9")
CONTROL=({"A":"RA","B":"UB","C":"HC"},
         {"A":"MA","BT":"TT","BZ":"TZ","C":"RC"},
         {"A":"EARLY","B":"UPPER","C":"BASE"})
FIELDS="scores days P V S C pairs".split()


def read_round(index):
    folder=SIX/("study","study02","study03")[index]
    data=(folder/"summary01.jsonl").read_bytes()
    require(sha256(data).hexdigest()==SUMMARIES[index],"receipt")
    begin,end=map(json.loads,data.splitlines())
    require(begin["event"]=="START" and end["event"]=="SUCCESS" and begin["calls"]==end["calls"]==0,"scope")
    tables={}
    for name in FIELDS:
        item=end["files"][name]
        rows=csv_rows(folder/"tables"/(name+".csv"),item["sha"])
        require(len(rows)==item["rows"],"count")
        tables[name]=rows
    frontier=csv_rows(folder/"frontier.csv",FRONTS[index])
    return tables,[r for r in frontier if r["group"]=="paths"]


def near(x,y):
    require(abs(x-y)<=D("2e-10"),"money mismatch")


def series():
    result=[]
    for n,ctrl in enumerate(CONTROL):
        t,f=read_round(n)
        order=[x["name"] for x in f]
        require(order[0]=="REF" and len(set(order))==len(order),"path IDs")
        for i,v in enumerate(f):
            p=order[i]
            name=p if p=="REF" else f"0{n+1}-"+p
            stats=one(t["scores"],p=p,view="primary")
            money=one(t["C"],i=i,period="R")
            def flow(year):
                return D(one(t["C"],i=i,period=year)["xs"])*WEIGHT
            row={k:D(stats[field]) for k,field in COLUMNS.items()}
            row.update(excess=flow("R"),k=D(one(t["S"],i=i,p=5)["k"])*WEIGHT)
            for k,value in row.items():
                near(value,D(v[k]))
            for k in ("gross","fee","rf","net"):
                row[k]=D(money[k])*WEIGHT
            near(row["gross"]-row["fee"]-row["rf"],row["excess"])
            for k,value in TARGET.items():
                row["minus_"+k]=row[k]-value
            yearly={year:flow(year) for year in range(2015,2022)}
            near(sum(yearly.values()),row["excess"])
            row["X2020"]=yearly[2020]
            row["outside2020"]=row["excess"]-yearly[2020]
            row["march2020"]=D(one(t["days"],p=p,field="period",key="2020-03")["xs"])*WEIGHT
            row["positive_years"]=sum(v>0 for v in yearly.values())
            row["buys"]=int(one(t["S"],i=i,p=5)["n"])
            if p=="REF" and n:
                for k,v in row.items():
                    near(v,result[0][k])
                continue
            row.update(same=None,corr=None,joint=None,joint_corr=None,direct=None,passed=None,
                       direct_positive=None,positive_REF=None)
            if i:
                for k in ("all","common","overlap"):
                    rec=one(t["P"],i=0,j=i,part="R",field="net" if k=="all" else k)
                    if k=="all":
                        row["corr"]=D(rec["corr"])
                    if k=="overlap":
                        row.update(joint=int(rec["n"]),joint_corr=D(rec["corr"]))
            if p in ctrl:
                row["same"]=int(one(t["V"],a=i,b=0,p=5,kind="same")["n"])
                row["direct"]=ctrl[p]
                for label,b in (("positive_REF","REF"),("direct_positive",ctrl[p])):
                    values=[D(one(t["pairs"],a=p,b=b,part=part)["delta_"+field])
                            for part in ("R1","R2") for field in ("X","K")]
                    row[label]=sum(v>0 for v in values)
            row["passed"]=sum(row[k]>=v for k,v in TARGET.items())
            result.append(dict(name=name,center=p in ctrl,**row))
    require(len(result)==28 and sum(r["center"] for r in result)==10,"sample")
    for row in result:
        for label,fields in GROUPS.items():
            row["above_"+label]=" ".join(r["name"] for r in result if dominates(r,row,fields))
    return result


if __name__=="__main__":
    data=series()
    out=HERE/"three.csv"
    if sys.argv[1:]==["publish"]:
        with out.open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=data[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    if sys.argv[1:]==["verify"]:
        expected=[{k:"" if value is None else str(value) for k,value in row.items()} for row in data]
        require(list(csv.DictReader(out.read_text().splitlines()))==expected,"table")
    for k in GROUPS:
        print(k,[r["name"] for r in data if not r["above_"+k]])
    print(len(data),sum(r["center"] for r in data))
