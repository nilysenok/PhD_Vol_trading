"""Chronological contrasts, directional permissions, risk and single-window barriers."""
from decimal import Decimal as D
from aggregate_s605 import one,NAMES,BOTH,PAIRS,require
from check_totals import matching,total,EXPECTED


def composition(t,show,scaled,render):
    rows=[]
    for a,b in EXPECTED:
        s=matching(t["support"],center=a,control=b)
        def pair(k):
            return "/".join(one(s,part=p,group=k)["keys"] for p in BOTH)
        rows.append([a+"/"+b,*[pair(k) for k in ("both","left","right","filled_both",
                     "filled_left","filled_right","changed_left","changed_right")]])
    supply=render(["Пара","Обе","Слева","Справа","Обе купили","Только слева","Только справа",
                   "Замена Л","Замена П"],rows)
    rows=[]
    for a,b in EXPECTED:
        c=matching(t["composition"],a=a,b=b)
        def amounts(k,f):
            return "/".join(show(one(c,part=p,group=k)[f],3) for p in BOTH)
        rows.append([a+"/"+b,amounts("only_a","net"),amounts("only_b","net"),amounts("rank","K"),
                     amounts("carry","net"),amounts("only_a","K"),amounts("only_b","K")])
    result=render(["Пара","net Л","net П","ΔK ранг","Перенос","K Л","K П"],rows)
    return dict(supply=supply,split=result)


def levels(t,show,scaled,render):
    rows=[]
    for a in ("AU","AD","BU","BJ","CM","CX","CY"):
        for p in BOTH:
            r=one(t["effects"],name=a,part=p,group="local")
            f=matching(t["state"],path=a,part=p,state="NOT_READY")
            rows.append([a+" "+p,show(total(f,"n"),0),*[show(r[k],0)
                         for k in ("n","dates","papers","buys")],show(r["net"],4)])
    local=render(["Сигнал","Неготовность","Своих прав","Дат","Бумаг","REF купил","net REF"],rows)
    rows=[]
    for name in NAMES:
        e=matching(t["time"],path=name)
        f=matching(t["duration"],path=name)
        def n(k):
            return show(total([r for r in f if k(r)],"n"),0)
        rows.append([name,*[show(total(e,k),0) for k in ("late","zero_v","changed")],
                     n(lambda r:int(r["days"])>1),n(lambda r:r["over6"]=="True"),
                     n(lambda r:r["delayed"]=="True"),n(lambda r:r["marked"]=="True")])
    wait=render(["Книга","Позже","Без веса","Смена","Дольше дня","Свыше 6","После срока","Остаток"],rows)
    return dict(local=local,waits=wait)


def whole(value,grid):
    limit={"B7":128,"B4":16}[grid]
    require(isinstance(value,str) and value and value.isascii(),"counter format")
    x=D(value)
    require(x.is_finite() and 1<=x<=limit and x==x.to_integral_value(),"counter range or fraction")
    return int(x)


def verify_counters(t):
    counts={}
    for mask in t["masks"]:
        key=tuple(mask[k] for k in ("a","b","part","metric","grid"))
        pair=tuple(int(mask[k]) for k in ("n","nmax"))
        require(counts.setdefault(key,pair)==pair,"mask counters")
    require(len(counts)==152,"two grids")
    for row in t["pairs"]:
        a,b,part=(row[k] for k in ("a","b","part"))
        for f in ("X","K"):
            for grid in ("B7","B4"):
                vals=[row["_".join((f,grid,k))] for k in ("n","nmax")]
                if (a,b) in PAIRS:
                    require(tuple(whole(v,grid) for v in vals)==counts[a,b,part,f,grid],"pair counters")
                else:
                    require(vals==["",""],"auxiliary counts")


def concentration(t,show,render):
    verify_counters(t)
    rows=[]
    for a,b in PAIRS:
        cells=[]
        for part in BOTH:
            counts=[]
            for x in ("X","K"):
                tests=matching(t["omissions"],a=a,b=b,part=part,metric=x,change="True")
                counts.extend([str(len(matching(tests,axis=k))) for k in ("Y","P")])
            cells.append("/".join(counts))
        p=matching(t["pairs"],a=a,b=b)
        def minimum(k):
            return str(min(whole(r[f+"_"+k],k[:2]) for f in ("X","K") for r in p))
        rows.append([a+"/"+b,*cells,*[minimum(g+"_"+k) for g in ("B7","B4") for k in ("n","nmax")]])
    masks=render(["Пара","Смены R1","Смены R2","n7","max7","n4","max4"],rows)
    rows=[]
    for p in NAMES:
        z=matching(t["drawdown"],p=p)
        low=min(z,key=lambda r:D(r["dd"]))
        require(len(z)==17,"individual drawdowns")
        rows.append([p,low["t"],show(D(low["dd"])*100,3),show(low["fall_sessions"],0),
                     show(low["wait_sessions"],0),"да" if low["recovery"] else "нет",
                     str(sum(not r["recovery"] and D(r["dd"])<0 for r in z))])
    worst=render(["Книга","Бумага","DD","Спад","После дна","Восст.","Осталось"],rows)
    return dict(omitted=masks,weak=worst)


def evidence(t,show,scaled,divided,render):
    return {**composition(t,show,scaled,render),**levels(t,show,scaled,render),**concentration(t,show,render)}
