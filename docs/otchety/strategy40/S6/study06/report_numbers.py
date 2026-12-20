"""Printed S6-06 statements. Aggregate strings in, text only out."""
from aggregate_s606 import (D,one,matching as sub,total,WEIGHT,require,integer,BOTH,PRIMARY,NAMES,
                            CENTERS,COLUMNS,TARGET,screens,coordinates)
from check_totals import PAIRS,EXTRA,CONDITIONAL


def show(x,n=3):
    if x is None or x=="":
        return "—"
    if n==0:
        require(D(x)==int(D(x)),"whole")
        return f"{int(D(x)):,}".replace(","," ")
    if not D(x):
        return "0"
    text=f"{D(x):.{n}f}"
    if D(text)==0:
        text=f"{D(x):.4E}"
    return text.replace(".",",").replace("-","−")


def render(header,rows):
    n=len(header)
    require(rows and all(len(r)==n for r in rows),"columns")
    return "\n".join("| "+" | ".join(r)+" |" for r in [header,["---"]+["---:"]*(n-1),*rows])


def pp(x,n=4):
    return show(D(x)*100,n) if x not in ("",None) else "—"


def div(x,n,scale=1,precision=3):
    return show(D(x)*scale/D(n),precision) if D(n) and x not in ("",None) else "—"


def pair(t,a,b,part):
    return one(t["pairs"],a=a,b=b,part=part)


def books(t):
    out={}
    result=screens(t)
    rows=[]
    for p in ("CTRL",*NAMES):
        m=one(t["scores"],p=p,view="normalized_cut_fullraw" if p=="CTRL" else "primary")
        gates=["—","—"]
        if p!="CTRL":
            r=one(result,name=p)
            gates=[str(5-len(r["primary"].split())),str(4-len(r["goals"].split()))]
        rows.append([p,*[show(m[v],n) for v,n in zip(COLUMNS.values(),(4,4,4,4,6,5,3))],*gates])
    out["scores"]=render(["Книга","Sharpe","Год","DD","Дни","Мера","W5","Участие","Из 5","Из 4"],rows)
    rows=[]
    for p in ("REF",*CENTERS):
        m=coordinates(t,p)
        rows.append([p,*[show(m[k]-v,4) for k,v in TARGET.items()]])
    out["distance"]=render(["Книга","ΔSharpe","Δгод","ΔDD","Δдни"],rows)
    rows=[]
    for i,p in enumerate(NAMES):
        c=one(t["C"],i=i,period="R")
        r=one(t["S"],i=i,p=5)
        rows.append([p,show(r["n"],0),*[show(D(c[k])*WEIGHT,4) for k in ("gross","fee","net","rf","xs")],
                     show(D(r["k"])*WEIGHT,4),show(D(c["limit"])*10000) if c["limit"] else "—"])
    out["money"]=render(["Книга","Входов","Валовой","Плата","net","Ставка","X","K","Предел, б.п."],rows)
    rows=[]
    for a,b in PAIRS+EXTRA:
        rows.append([a+" / "+b,*[show(pair(t,a,b,p)["delta_"+k],4) for p in BOTH for k in ("net","X","K")]])
    out["pairs"]=render(["Пара","net R1","X R1","K R1","net R2","X R2","K R2"],rows)
    rows=[]
    for a in PRIMARY:
        z=one(result,name=a)
        groups=[r for r in t["support"] if r["center"] in (a,"E_"+a)]
        votes=sub(t["tests"],center=a)
        rows.append([a,str(len(groups)-z["failed_coverage"])+"/"+str(len(groups)),
                     str(z["positive"])+"/"+str(len(votes)),str(z["missing"]),str(z["unstable"]),z["stage"]])
    out["outcome"]=render(["Центр","Охват","Положительные","Без знака","Неустойчивые D","Решение"],rows)
    return out


def costs(t):
    out={}
    rows=[]
    for a in CENTERS:
        for p in BOTH:
            x=one(t["amounts"],path=a,part=p,group="DAY")
            rows.append([a+" "+p,show(x["buys"],0),show(x["sides"],0),*[show(x[k],4)
                          for k in ("unit","paid","hurdle","breakeven")],
                         *[pp(x[k]) for k in ("net","xs","stress1","stress5")]])
    out["costs"]=render(["День","Входов","Сторон","Валовой","Плата","Порог X","Предел","net","X","X +1",
                         "X +5"],rows)
    rows=[]
    for a in CENTERS:
        f=one(t["amounts"],path=a,part="R",group="DAY")
        g=one(t["amounts"],path=a,part="R",group="prompt")
        r=one(t["reservation"],path=a,part="R")
        rows.append([a,*[pp(f[k]) for k in ("gn","gi","b","dv")],show(g["buys"],0),pp(g["net"]),
                     show(r["negative"],0),pp(r["lowest"]),pp(r["deficit"])])
    out["charges"]=render(["День","Первый","Прочие","Тела","Выплаты","В срок","net в срок",
                            "Дефицитов","Мин. касса","Дефицит"],rows)
    rows=[]
    for a in CENTERS[3:]:
        for p in BOTH:
            r=one(t["evening"],path=a,part=p)
            row=[a+" "+p,show(r["day_buys"],0)]
            for k in ("net","xs"):
                row.extend([pp(r[k+s]) for s in ("_day","_night","_delta")]+[show(r["add_"+k],4)])
            rows.append(row)
    out["evening"]=render(["Книга","День, n","День","Вечер","Δnet","До net","X дня","X вечера","ΔX",
                            "До X"],rows)
    rows=[]
    for a in CENTERS[3:]:
        for p in BOTH:
            r=sub(t["replacement"],path=a,part=p)
            groups=[sub(r,case=x) for x in ("common","failed_day","sold_day","held_day","chain_loss","chain_gain",
                                             "order_only")]
            rows.append([a+" "+p,*[show(total(g,"n"),0) for g in groups],
                         pp(-sum(total(g,"ref") for g in groups[1:4])),
                         pp(total(groups[5],"net")-total(groups[4],"ref"))])
    out["swaps"]=render(["Книга","Общие","Без входа","Продал","Держит","Цепь −","Цепь +","Заявка",
                          "Прямой Δ","Цепь Δ"],rows)
    rows=[]
    for a in CENTERS[3:]:
        for p in BOTH:
            r=sub(t["morning"],left=a,right=a[-1],part=p)
            lost=sub(r,fill_a=False,fill_b=True)
            gain=sub(r,fill_a=True,fill_b=False)
            rows.append([a+" "+p,show(total(lost,"n"),0),pp(-total(lost,"net_right")),
                         show(total(gain,"n"),0),pp(total(gain,"net_left")),
                         pp(total(r,"net_left")-total(r,"net_right"))])
    out["occupied"]=render(["Книга","Ушло","Вклад ухода","Пришло","Вклад новых","Δ дня"],rows)
    rows=[]
    for a in CENTERS:
        for p in BOTH:
            r=one(t["amounts"],path=a,part=p,group="prompt")
            f=one(t["amounts"],path=a,part=p,group="DAY")
            rows.append([a+" "+p,*[pp(x["daily_"+k]) for x in (f,r) for k in ("net","xs")],
                         pp(D(f["daily_net"])-D(r["daily_net"])),pp(D(f["daily_net"])-D(f["net"]),6)])
    out["prompt"]=render(["Книга","net дня","X дня","net в срок","X в срок","Иной выход","Перенос net"],rows)
    return out


def matched(t):
    rows=[]
    tails=[]
    for a,b in CONDITIONAL:
        for p in BOTH:
            conditions=dict(a=a,control=b,part=p)
            raw=sub(t["means"],**conditions)
            left,right=[sub(raw,side=s) for s in ("left","right")]
            gaps=[]
            for stage in ("before","kept","weighted"):
                x,y=[one(h,stage=stage)["net"] for h in (left,right)]
                gaps.append(show(D(x)-D(y),4) if x and y else "—")
            test=one(t["sensitivity"],**conditions,omission="all")
            others=[r for r in sub(t["sensitivity"],**conditions) if r["omission"]!="all"]
            count=sum(r["original_sign"]!=test["original_sign"] for r in others)
            tag=a+" / "+b+" "+p
            size=lambda x:"/".join(test[x+"_"+k] for k in ("buys","dates","papers"))
            rows.append([tag,size("left"),size("right"),test["weight"],*gaps,str(count)])
            v=one(t["matched"],**conditions)
            tails.append([tag,*[show(v[k],4) for k in ("m1","m2","gross","fee","D","rf","xs")]])
    return {"D":render(["Пара","Да","Нет","Масса","До","Общие","D","Смен"],rows),
            "D_parts":render(["Пара","Да","Нет","Δ до платы","Δ платы","D","Δ ставки","ΔX"],tails)}


def tables(t):
    from report_path import path,clock
    from report_risk import risk
    from report_cells import cells
    out={}
    for fn in (books,costs,matched,path,clock,risk,cells):
        for k,table in fn(t).items():
            require(k not in out,"duplicate print")
            out[k]=table
    return out
