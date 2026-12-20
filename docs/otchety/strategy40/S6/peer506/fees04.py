"""Original unit reference and cash-reserving books use distinct notionals."""
from fractions import Fraction as Q
from math import fsum
from cash506 import PARTS,BOOKS,YEARS,DAY,rows,one,require

SIZE=Q(float(Q(2000,2001)))


def commission(book,t,near):
    b,s=t['buy'],t['sell']
    require(book in BOOKS and 0<=s<=b and int(s)==s and int(b)==b,"sides")
    unit=Q(1) if book=="REF118" else SIZE
    turnover=(b+s)*unit/17
    near(t["u"],turnover)
    near(t["fee"],turnover/2000)
    near(t["fee"],(b+s)/(2000 if book=="REF118" else 2001)/17)


def inventory(d):
    for table in ("components","path","reserve","delay"):
        require(all(r["book"] in BOOKS[1:] for r in d[table]),"outside cash accounts "+table)
    require(not rows(d["path"],book="E_REF"),"day account")
    for r in d["components"]:
        require(r["part"] in PARTS and r["kind"] in {"DAY","NIGHT"},"campaign")
        if r["book"]=="E_REF":
            require(r["kind"]=="NIGHT","evening")
        if r["book"] in DAY:
            require(r["kind"]=="DAY","day")


def portfolios(d,near):
    inventory(d)
    cols="net fee rf xs gn gi dv b u buy sell".split()
    yr=d["ticker_year"]
    require(len(yr)==len({(r["book"],r["t"],str(r["year"])) for r in yr})==26*17*7,"year ticker")
    names={r["t"] for r in yr}
    require(len(names)==17 and {str(r["year"]) for r in yr}==set(YEARS) and
            {r["book"] for r in yr}==set(BOOKS),"inventory")
    for r in yr:
        near(r["gn"]+r["gi"]+r["b"]+r["dv"],r["net"]+r["fee"])
        near(r["net"]-r["rf"],r["xs"])
        near(r["fee"],r["u"]*.0005)
    result={}
    for a in BOOKS:
        totals=one(d["slices"],book=a,group="total",label="R")
        near(one(d["scores"],book=a)["trades"],totals["buy"])
        commission(a,totals,near)
        near(one(d["trades"],book=a,group="all")["sum_net"],totals["net"])
        for g in ("t","year","month","quarter","part","regime","vol","liq","losses"):
            sections=rows(d["slices"],book=a,group=g)
            for k in cols:
                near(fsum(r[k] for r in sections),totals[k])
        hours=rows(d["hours"],book=a)
        require(len(hours)==4 and {int(r["hour"]) for r in hours}==set(range(4)) and
                all(float(r["hour"]).is_integer() for r in hours),"four hours")
        for table in ("hours","season") + (() if a=="REF118" else ("components",)):
            near(fsum(r["net"] for r in rows(d[table],book=a)),totals["net"])
        for part in (*PARTS,"R"):
            y=[r for r in yr if r["book"]==a and (part=="R" or (int(r["year"])<2019)==(part=="R1"))]
            v=totals if part=="R" else one(d["slices"],book=a,group="part",label=part)
            cash={k:fsum(r[k] for r in y) for k in cols}
            for k in cols:
                near(cash[k],v[k])
            clock=[one(d["clock"],book=a,part=p) for p in PARTS if p==part or part=="R"]
            for src,dst in (("x","xs"),("funding","rf"),("fee","fee"),("n","buy"),("net","net")):
                near(fsum(r[src] for r in clock),v[dst])
            cash.update({k:fsum(r[k] for r in clock) for k in ("entry_net","clean","k","reduced")})
            cash["gross"]=cash["net"]+cash["fee"]
            if part=="R":
                near(cash["k"],cash["reduced"])
                near(cash["net"],cash["entry_net"])
                for t in rows(d["tail"],book=a):
                    near(t["removed"]+t["left"],v["net"])
                    if t["top"]==5:
                        near(t["left"],cash["k"])
            elif a!="REF118":
                legs=rows(d["components"],book=a,part=part)
                near(fsum(r["net"] for r in legs),cash["entry_net"])
                day=rows(d["path"],book=a,part=part)
                daily=fsum(x["net_sum"] for x in day)/17
                night=fsum(x["net"] for x in legs if x["kind"]=="NIGHT")
                near(daily+night,cash["entry_net"])
                cash.update(day=daily,night=night)
            result[a,part]=cash
    return result
