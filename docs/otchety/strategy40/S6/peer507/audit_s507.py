"""Cross-check a supplied set of 44 aggregate lists. This module has no path or data reader."""
from collections import defaultdict
from itertools import product
from math import fsum
import re
from model_s507 import (BOOKS,COLUMNS,PARTS,YEARS,MAIN,WEIGHT,check,index,flag,natural,
                        real,labels,pairings,status,same)
from exact_s507 import (read_means,reconstruct,shapes,coarse,omissions)
from money_s507 import (PERIODS,AXES,amount,contrast,fronts,masks,paths,reserves,exchange)


def groupby(rows,fields):
    out=defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in fields)].append(r)
    return out


def conditional(data,names):
    expected=labels()
    grouped={}
    for table in ("support","complete","cells","shapes","attrition","exclusions"):
        by=grouped[table]=groupby(data[table],["book","part"])
        check(set(by)<=set(expected),"excess key "+table)
        for key,bucket in by.items():
            for r in bucket:
                for k,v in expected[key].items():
                    check(type(r[k]) is type(v) and r[k]==v,(key,k,"base"))
    results=[]
    for key in expected:
        ref,=grouped["support"][key]
        compact,=grouped["complete"][key]
        check(re.fullmatch("[0-9a-f]{64}",ref["evidence"]) is not None,"evidence seal")
        read_means(compact)
        for side in range(2):
            for k in ("n","dates","tickers"):
                field="raw"+str(side)+"_"+k
                check(compact[field]<=ref[field],"restricted raw set")
        cells=reconstruct(grouped["cells"][key],ref,names)
        full=omissions(ref,grouped["exclusions"][key],cells,names)
        cap=coarse(grouped["attrition"][key],cells)
        shapes(grouped["shapes"][key],cells)
        results.append((key,ref["weight"],cap,ref["sign"],compact["sign"],str(full[7])))
    check(len(data["shapes"])==640 and len(data["exclusions"])==1640,"condition layout")
    return results


def clocks(data,summary):
    keys=index(data["clock"],("book","part"))
    check(set(keys)==set(product(BOOKS,PARTS)),"clock keys")
    money=index((r for r in data["slices"] if r["group"] in ("total","part")),("book","label"))
    check(set(money)==set(product(BOOKS,PERIODS)),"slice totals")
    for p in BOOKS:
        left,right=[keys[p,part] for part in PARTS]
        for part in PARTS:
            a,r=keys[p,part],money[p,part]
            amount(r)
            for k,v in (("x","xs"),("net","net"),("funding","rf"),("fee","fee")):
                same(a[k],r[v],"clock "+k)
            same(a["entry_net"]-a["entry_out"],a["k"],"purchase rank")
            same(a["net"]-a["financial_out"],a["reduced"],"accrual rank")
            same(a["n"],r["buy"],"purchase count")
        total=money[p,"R"]
        for k in ("net","fee","gn","gi","dv","b","u","rf","xs","exp","buy","sell"):
            same(total[k],money[p,"R1"][k]+money[p,"R2"][k],"parts "+k)
        same(left["k"]+right["k"],left["reduced"]+right["reduced"],"rank sum")
        same(left["entry_net"]+right["entry_net"],total["net"],"entry sum")
        same(summary[p]["trades"],total["buy"],"full purchase count")
        nominal=1. if p=="REF118" else float(WEIGHT)
        same(total["fee"],(total["buy"]+total["sell"])*nominal*.0005/17,"fee")
    return money,keys


def calendars(data,money):
    years=index((r for r in data["slices"] if r["group"]=="year"),("book","label"))
    check(set(years)==set(product(BOOKS,map(str,YEARS))),"all years")
    trows=data["ticker_year"]
    names={r["t"] for r in trows}
    check(len(names)==17 and all(type(t) is str and t for t in names),"17 names")
    keys=index(trows,("book","t","year"))
    check(set(keys)==set(product(BOOKS,names,YEARS)),"year-symbol grid")
    days={part:natural(money["A",part]["dates"]) for part in PARTS}
    for b in BOOKS:
        for part,calendar in PARTS.items():
            groups=[years[b,str(y)] for y in calendar]
            check(sum(r["dates"] for r in groups)==days[part]==money[b,part]["dates"],"calendar")
            for k in ("net","rf","fee","gn","gi","b","dv","xs","u","exp","buy","sell"):
                same(fsum(r[k] for r in groups),money[b,part][k],"annual "+k)
                for year in calendar:
                    same(fsum(keys[b,t,year][k] for t in names),years[b,str(year)][k],"by ticker "+k)
    annual={a:{y:years[a,str(y)]["net"]-years[b,str(y)]["net"] for y in YEARS} for a,b in MAIN.items()}
    return names,days,annual


def differences(data,money,clock):
    full=pairings()[-1]
    changes=index(data["differences"],("a","b","part"))
    check(set(changes)=={(*pair,t) for pair in full for t in PERIODS},"186 comparisons")
    for (a,b,t),r in changes.items():
        real(r["clean"])
        contrast(r,money[a,t],money[b,t])
        for k in ("entry_net","k","reduced"):
            parts=PARTS if t=="R" else [t]
            val=fsum(clock[a,i][k]-clock[b,i][k] for i in parts)
            same(val,r[k],"derived "+k)
        if t=="R":
            same(r["k"],r["reduced"],"whole rank")
            same(r["net"],r["entry_net"],"whole result")
    return changes


def decisions(data,changes):
    stage=index(data["stage"],("book","part"))
    check(set(stage)=={(prefix+a,t) for prefix in ("","E_") for a in MAIN for t in PARTS},"stage keys")
    for (code,part),r in stage.items():
        def mandatory(k):
            return [x for x in data[k] if x["part"]==part and x["required"] and x["book"][:-2]==code]
        rows=mandatory("support")
        years=[x for x in mandatory("exclusions") if x["excluded"] in set(map(str,PARTS[part]))]
        for name,group,pr in (("required",rows,""),("years",years,"year_")):
            check(len(group)>0 and r[name]==status(group),"stage "+name)
            check(len(group)==r[pr+"eligible"] and
                  sum(x["status"]=="SUPPORTED" for x in group)==r[pr+"sufficient"],"mandatory counts")
        comps=[changes[a,b,part] for a,b in pairings()[0] if a==code]
        ok=all(x["net"]>0 and x["xs"]>0 and x["clean"]>0 and x["k"]>=0 for x in comps)
        check(flag(r["money"])==ok,"absolute contrasts")
    return stage


def verify(data,attempts=None):
    check(set(data)==COLUMNS,"aggregate names")
    scores={r["book"]:r for r in data["scores"]}
    check(len(data["scores"])==26 and set(scores)==set(BOOKS),"scores")
    better=fronts(data["fronts"],scores)
    money,clock=clocks(data,scores)
    names,days,annual=calendars(data,money)
    masks(data["maxT"],data["adjustment"],annual,days,attempts)
    changes=differences(data,money,clock)
    exchanges=exchange(data["exchange"],changes)
    paths(data["path"],data["timing"])
    wanted=reserves(data["reserve"])
    for p in BOOKS[1:]:
        same(sum(wanted[p,t] for t in PARTS),scores[p]["trades"],"requested executions")
    evidence=conditional(data,names)
    stage=decisions(data,changes)
    return dict(front=[p for p,v in better.items() if not v],dates=days,conditional=evidence,
                exchanges=len(exchanges),differences=len(changes),
                supported=sum(r["status"]=="SUPPORTED" for r in data["support"]),
                complete=sum(r["status"]=="SUPPORTED" for r in data["complete"]),
                stages=[(b,t,r["required"],r["years"],r["money"]) for (b,t),r in sorted(stage.items())])
