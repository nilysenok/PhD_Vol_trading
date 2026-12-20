"""Concentration by ticker, period and intensity of turnover in a fixed book."""
from decimal import Decimal as D
from aggregate_s605 import NAMES,one,require
from check_totals import matching,total,EXPECTED


def cost(t,x):
    r=one(t["C"],i=NAMES.index(x),period="R")
    return [D(r[k]) for k in ("gross","fee","net","rf","xs")]


def relative(t,a,b):
    g,f,m,r,x=[v-u for v,u in zip(cost(t,a),cost(t,b))]
    require(abs(g-f-m)<=D("2e-10") and abs(m-r-x)<=D("2e-10"),"relative cost")
    return g,-f,m,-r,x


def ranges(rows,key):
    by=matching(rows,field=key)
    require(by and len({r["key"] for r in by})==len(by),"aggregate categories")
    totals=[D(r["xs"]) for r in by]
    lo=min(totals)
    hi=max(totals)
    low=by[totals.index(lo)]["key"]
    high=by[totals.index(hi)]["key"]
    return low,lo,high,hi,sum(v>0 for v in totals),sum(v<0 for v in totals)


def breadth(t,show,scaled,render):
    rows=[]
    for p in NAMES:
        days=matching(t["days"],p=p)
        totals=one(days,field="all")
        signs=[]
        for field in ("t","quarter","period","month"):
            low,lo,high,hi,pos,neg=ranges(days,field)
            signs.append(str(pos)+"/"+str(neg))
            if field=="t":
                people=[low+" "+scaled(lo),high+" "+scaled(hi)]
        require(len(matching(days,field="t"))==17,"tickers")
        rows.append([p,*signs,*people,show(totals["wins"],0),show(totals["active"],0)])
    return render(["Путь","Бумаг","Кварталов","Месяцев","Сезон","Минимум","Максимум","В плюс","Активно"],rows)


def spread(t,show,scaled,divided,render):
    rows=[]
    for a,b in EXPECTED:
        rows.append([a+"/"+b,*[scaled(v,4) for v in relative(t,a,b)]])
    savings=render(["Пара","До платы","Экономия платы","Δnet","Экономия ставки","ΔX"],rows)
    rows=[]
    for p in NAMES:
        n=total(matching(t["time"],path=p),"filled")
        rows.append([p,show(n,0),*[divided(v*10000,n,3) for v in cost(t,p)]])
    unit=render(["Книга","Куплено","До платы","Плата","net","Ставка","X"],rows)
    return dict(concentration=breadth(t,show,scaled,render),savings=savings,unit=unit)
