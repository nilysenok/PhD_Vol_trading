"""Rebuild the three possible decisions for mandatory controls only."""
import audit_s507 as a
from model_s507 import PARTS,MAIN,CONTROLS,index,check,status,natural,real,pairings


def condition(r):
    return all(real(r[k])>0 for k in ("net","xs","clean")) and real(r["k"])>=0


def evaluate(book,part,clock,changes):
    prefix="E_" if book.startswith("E_") else ""
    controls=[prefix+k for k in CONTROLS[book[-1]]]
    if prefix:
        controls.append("E_REF")
    check(set(controls)=={r for l,r in pairings()[0] if l==book},"control coverage")
    def available(name):
        sides=[name]
        if name.startswith("E_") and name!="E_REF":
            sides.append(name[2:])
        return min(natural(clock[key,part]["n"]) for key in sides)>0
    absent=[p for p in (book,*controls) if not available(p)]
    failed=[]
    if book not in absent:
        for right in controls:
            if right not in absent and not condition(changes[book,right,part]):
                failed.append(right)
    result=False if failed else None if absent else True
    return result,",".join(absent),",".join(failed)


def decisions(data,changes,clock):
    stage=index(data["stage"],("book","part"))
    check(set(stage)=={(prefix+x,t) for prefix in ("","E_") for x in MAIN for t in PARTS},"stage keys")
    for (book,part),r in stage.items():
        def mandatory(k):
            return [x for x in data[k] if x["part"]==part and x["required"] and x["book"][:-2]==book]
        rows=mandatory("support")
        years=[x for x in mandatory("exclusions") if x["excluded"] in set(map(str,PARTS[part]))]
        for name,group,pr in (("required",rows,""),("years",years,"year_")):
            check(len(group)>0 and r[name]==status(group),"stage "+name)
            check(len(group)==r[pr+"eligible"] and
                  sum(x["status"]=="SUPPORTED" for x in group)==r[pr+"sufficient"],"mandatory counts")
        result,missing,failed=evaluate(book,part,clock,changes)
        check(r["no_fills"]==missing and r["failed"]==failed,"availability or refusal list")
        check(r["money"] is result,"three-valued money")
    return stage


def review(data):
    check(set(data)==a.COLUMNS,"aggregate names")
    scores={r["book"]:r for r in data["scores"]}
    check(len(data["scores"])==26 and set(scores)==set(a.BOOKS),"scores")
    better=a.fronts(data["fronts"],scores)
    money,clock=a.clocks(data,scores)
    names,days,annual=a.calendars(data,money)
    a.masks(data["maxT"],data["adjustment"],annual,days)
    changes=a.differences(data,money,clock)
    exchanges=a.exchange(data["exchange"],changes)
    a.paths(data["path"],data["timing"])
    wanted=a.reserves(data["reserve"])
    for p in a.BOOKS[1:]:
        a.same(sum(wanted[p,t] for t in PARTS),scores[p]["trades"],"requested executions")
    evidence=a.conditional(data,names)
    stage=decisions(data,changes,clock)
    return dict(front=[p for p,v in better.items() if not v],dates=days,conditional=evidence,
                exchanges=len(exchanges),differences=len(changes),
                supported=sum(r["status"]=="SUPPORTED" for r in data["support"]),
                complete=sum(r["status"]=="SUPPORTED" for r in data["complete"]),
                stages=[(b,t,r["required"],r["years"],r["money"],r["no_fills"],r["failed"])
                        for (b,t),r in sorted(stage.items())])
