"""Recompute the signed effects on pairs and all four D/J cells using rationals."""
from fractions import Fraction as Q
import json
import pandas as pd
from schema505 import require

COMPARE=("A B A_O B_O C_M C_L C_RX C_RY C_DX C_DY A_V B_V C_RX0 C_RY0 C_DX0 C_DY0 "
         "C_IN_R C_IN_D C_XM C_YM C_XX C_YY").split()
PARTS="R1","R2"
PREFIXES="","E_"


def direction(x):
    return int(x>0)-int(x<0)


def contrasts(means):
    if len(means)==2:
        return [means[1]-means[0]]
    low,d,j,both=means
    return [both-d,both-j,both-low,both-d-j+low]


def signed(x):
    a,b=x
    ratio=Q(int(a),int(b))
    require((str(ratio.numerator),str(ratio.denominator))==(a,b),"canonical fraction")
    return ratio


def decode(x):
    return json.loads(x) if isinstance(x,str) else x


def process(r):
    s=r["sides"]
    require(s==(4 if r["label"] in ("C_XX","C_YY") else 2),"sides")
    require(r["book"]==("E_" if r["combined"] else "")+r["label"],"name")
    weight=r["weight"]
    require(0<=r["common"]<=min(weight,r["cells"]) and bool(weight)==bool(r["common"]),"mass")
    keep=[]
    for i in range(s):
        for suffix in ("dates","tickers","n"):
            x=r[f"raw{i}_"+suffix]
            y=r[f"matched{i}_"+suffix]
            require(0<=y<=x<=r[f"raw{i}_n"] and y<=r[f"matched{i}_n"],"matched")
        require(r[f"matched{i}_n"]>=weight and bool(r[f"matched{i}_n"])==bool(weight),"positive support")
        keep.append(r[f"matched{i}_dates"]>=20 and r[f"matched{i}_tickers"]>=5)
    require(r["status"]==("SUPPORTED" if all(keep) else "INSUFFICIENT"),"support")
    means,items,front,inner=map(decode,(r["means"],r["contrasts"],r["prefix"],r["within"]))
    if not weight:
        require(all(pd.isna(r[k]) for k in ("contrast","sign","fresh","exact")),"absent")
        require(all(x is None for x in (items,means,front,inner)),"empty estimates")
        return []
    require(len(means)==len(front)==len(inner)==s,"mean count")
    vectors=[]
    for row,prefix,within in zip(means,front,inner):
        x,y,z=map(Q,row)
        require(x-y==Q(prefix) and y-z==Q(within),"prefix and within")
        vectors.append((x,y,z))
    expected=list(zip(*(contrasts(v) for v in zip(*vectors))))
    require(len(items)==len(expected),"interaction count")
    for record,calc in zip(items,expected):
        require(calc==tuple(map(signed,record["ratios"])),"effect")
        signs=list(map(direction,calc))
        require(record["signs"]==signs and record["agreement"]==(len(set(signs))==1),"signs")
    require(float(expected[0][0])==r["contrast"] and list(map(direction,expected[0]))==
            [r["sign"],r["fresh"],r["exact"]],"first contrast")
    require(all(x["agreement"] for x in items)==r["agreement"],"joint agreement")
    return expected


def count(table):
    results={}
    for row in table.to_dict(orient="records"):
        key=row["book"],row["part"],str(row.get("excluded","all"))
        require(key not in results and key[1] in PARTS,"duplicate")
        results[key]=row,process(row)
    positive=sum(z[0][0]>0 for _,z in results.values() if z)
    interactions=[z[-1] for _,z in results.values() if len(z)==4]
    amounts=[item for _,zz in results.values() for item in zz]
    return results,dict(rows=len(table),defined=sum(bool(v) for r,v in results.values()),
           supported=sum(r["status"]=="SUPPORTED" for r,v in results.values()),positive=positive,
           required=sum(r["required"] for r,v in results.values()),interactions=len(interactions),
           negative_interaction=sum(z[0]<0 for z in interactions),estimates=len(amounts),
           disagreements=sum(len(set(map(direction,z)))>1 for z in amounts),
           prefix_max=max((float(abs(a-b)) for a,b,c in amounts),default=None),
           within_max=max((float(abs(b-c)) for a,b,c in amounts),default=None))


def support(frames,real):
    full,seen=count(frames["support"])
    subs,dropped=count(frames["exclusions"])
    require(len(full)==88 and len(subs)==1804 and seen["required"]==40,"inventory")
    if not real:
        require((seen["supported"],seen["positive"],seen["negative_interaction"])==(88,72,8)
                and dropped["negative_interaction"]==164 and dropped["positive"]==1462
                and seen["disagreements"]==dropped["disagreements"]==0,"example")
    firms=set(frames["ticker_year"].t)
    lost=frames["attrition"].groupby(["book","part","side"])[["total","common","excluded"]].sum().to_dict("index")
    answer={}
    for part in PARTS:
        years=set(map(str,range(2015,2019) if part=="R1" else range(2019,2022)))
        for p in PREFIXES:
            for test in COMPARE:
                key=p+test
                rec,vals=full[key,part,"all"]
                for i in range(rec["sides"]):
                    r=lost.get((key,part,i),dict(total=0,common=0,excluded=0))
                    require(r["total"]==rec[f"raw{i}_n"] and r["common"]==rec[f"matched{i}_n"] and
                            r["total"]-r["common"]==r["excluded"],"attrition")
                changes=[]
                lower=[]
                for rm in sorted(years|firms):
                    r,alternative=subs[key,part,rm]
                    for i in range(rec["sides"]):
                        for field in ("dates","tickers","n"):
                            k=f"raw{i}_"+field
                            require(r[k]<=rec[k],"added entries")
                    if r["status"]!="SUPPORTED":
                        lower.append(rm)
                    if alternative and vals and any(direction(x[0])!=direction(y[0])
                                                   for x,y in zip(alternative,vals)):
                        changes.append(rm)
                answer[key+"_"+part]=dict(support=rec["status"],w=rec["weight"],required=rec["required"],
                       signs=[list(map(direction,z)) for z in vals],
                       dates=[rec[f"matched{i}_dates"] for i in range(rec["sides"])],
                       tickers=[rec[f"matched{i}_tickers"] for i in range(rec["sides"])],
                       lost=len(lower),flips=len(changes),bps=[10000*float(z[0]) for z in vals])
    return dict(full=seen,excluded=dropped,tests=answer)
