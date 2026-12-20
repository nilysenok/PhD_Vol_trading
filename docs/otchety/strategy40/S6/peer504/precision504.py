"""Reconcile the effect in stored, restarted and exact binary arithmetic."""
from fractions import Fraction
from math import gcd
import pandas as pd
from schema504 import require

COMPARE=("T A B B_N B_acc C C_L C_H A_T B_T C_T A_B A_C B_C A_er A_atr B_er B_atr "
         "C_er C_atr A_mask A_all A_grid B_down B_up").split()
PARTS="R1","R2"
PREFIXES="","E_"


def direction(x):
    return int(x>0)-int(x<0)


def ratio(r,prefix):
    n,d=[r[prefix+k] for k in ("num","den")]
    require(isinstance(n,str) and isinstance(d,str) and str(int(n))==n and str(int(d))==d
            and int(d)>0 and gcd(int(n),int(d))==1,"canonical ratio")
    q=Fraction(int(n),int(d))
    require(direction(q)==r[prefix+"sign"],"sign "+prefix)
    return q


def process(r):
    for k in ("weight","common","cells"):
        require(r[k]>=0 and int(r[k])==r[k],"cell count")
    w=r["weight"]
    require(r["common"]<=min(w,r["cells"]) and bool(w)==bool(r["common"]),"weight")
    good=True
    for side in ("yes_","no_"):
        for field in ("dates","tickers","n"):
            x,y=[r[side+s+field] for s in ("raw_","matched_")]
            require(0<=y<=x<=r[side+"raw_n"] and y<=r[side+"matched_n"],"power")
        n=r[side+"raw_n"]
        kept=r[side+"matched_n"]
        require(kept>=w and bool(kept)==bool(w),"matched")
        require((pd.isna(r[side+"loss"]) if not n else 1-kept/n==r[side+"loss"]),"attrition")
        good &= r[side+"matched_dates"]>=20 and r[side+"matched_tickers"]>=5
    require(r["status"]==("SUPPORTED" if good else "INSUFFICIENT"),"support")
    if w==0:
        require(all(pd.isna(r[p+k]) for p in ("","fresh_","exact_") for k in ("num","den","sign"))
                and pd.isna(r["contrast"]),"no estimate")
        return None
    raw,fresh,exact=[ratio(r,p) for p in ("","fresh_","exact_")]
    require(r["contrast"]==float(raw),"saved amount")
    for p,left,right in (("prefix",raw,fresh),("within",fresh,exact)):
        require(left-right==Fraction(r[p+"_yes"])-Fraction(r[p+"_no"]),"residual "+p)
    signs=tuple(map(direction,(raw,fresh,exact)))
    require(bool(r["agreement"])==(len(set(signs))==1),"agreement")
    return raw,fresh,exact


def count(table,near):
    results={}
    for row in table.to_dict(orient="records"):
        key=row["book"],row["part"],str(row.get("excluded","all"))
        require(key not in results and key[1] in PARTS,"duplicate")
        value=process(row)
        if value is not None and "a_yes" in row:
            for field in ("a","d"):
                a,b=row[field+"_yes"],row[field+"_no"]
                if not pd.isna(a) and not pd.isna(b):
                    near(a-b,row[field+"_gap"],field+" ratio")
        results[key]=row,value
    flags=[val for row,val in results.values() if val is not None]
    signs=[tuple(map(direction,z)) for z in flags]
    different=[z for z in signs if len(set(z))>1]
    return results,dict(rows=len(table),defined=len(flags),
          supported=sum(row["status"]=="SUPPORTED" for row,val in results.values()),
          disagreements=len(different),fresh_versus_exact=sum(a!=b for _,a,b in signs),
          exact_null=sum(b==0 for _,_,b in different),
          restarted_null=sum(a==b==0 for _,a,b in different),
          raw_positive=sum(a>0 for a,b,c in different),raw_negative=sum(a<0 for a,b,c in different),
          prefix_max=max((float(abs(a-b)) for a,b,c in flags),default=None),
          within_max=max((float(abs(b-c)) for a,b,c in flags),default=None))


def support(frames,omitted,near,real):
    full,seen=count(frames["support"],near)
    subs,dropped=count(frames["exclusions"],near)
    require(len(full)==100 and len(subs)==2050,"exposure inventory")
    if not real:
        require(seen["supported"]==100 and seen["disagreements"]==38 and
                dropped["disagreements"]==740,"synthetic power")
    firms=set(frames["ticker_year"].t)
    lost=frames["attrition"].groupby(["book","part","side"])[["n","common","lost"]].sum().to_dict("index")
    answer={}
    for part in PARTS:
        years=set(map(str,range(2015,2019) if part=="R1" else range(2019,2022)))
        for p in PREFIXES:
            for test in COMPARE:
                key=p+test
                rec,vals=full[key,part,"all"]
                for i,tag in enumerate(("no","yes")):
                    s=lost.get((key,part,i),dict(n=0,common=0,lost=0))
                    require(s["n"]==rec[tag+"_raw_n"] and s["common"]==rec[tag+"_matched_n"]
                            and s["n"]-s["common"]==s["lost"],"attrition cross-check")
                changes=[]
                lower=[]
                for rm in sorted(years|firms):
                    r,alternative=subs[key,part,rm]
                    for sid in ("yes","no"):
                        for field in ("dates","tickers","n"):
                            k=sid+"_raw_"+field
                            require(r[k]<=rec[k],"added entries")
                    if r["status"]!="SUPPORTED":
                        lower.append(rm)
                    if alternative and vals and direction(alternative[0])!=direction(vals[0]):
                        changes.append(rm)
                    if not pd.isna(r["net"]):
                        a,b=r["a"],r["b"]
                        for field,c in (("net","net"),("xs","x")):
                            near(omitted[a,part,rm,c]-omitted[b,part,rm,c],r[field],"exclusion")
                if test in COMPARE[:14]:
                    answer[key+"_"+part]=dict(support=rec["status"],w=rec["weight"],
                       signs=list(map(direction,vals)) if vals else None,
                       dates=[rec[g+"_matched_dates"] for g in ("yes","no")],
                       tickers=[rec[g+"_matched_tickers"] for g in ("yes","no")],
                       lost=len(lower),flips=len(changes),bps=10000*float(vals[0]) if vals else None)
    return dict(full=seen,excluded=dropped,tests=answer)
