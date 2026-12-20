"""Simultaneous risk dates, ticker intersections and fixed rankings."""
from itertools import combinations
from report_numbers import show,render,sub,total,one,CENTERS,BOTH,D,pp,NAMES,WEIGHT,require,integer


def extrema(rows,key,factor):
    if not rows:
        return "—"
    r=min(rows,key=lambda x:(D(x["net"]),x[key]))
    return r[key]+" / "+show(D(r["net"])*factor,4)


def overlap(t,x,y,part):
    i,j=sorted(map(NAMES.index,(x,y)))
    a=sub(t["P"],i=i,j=j,part=part)
    b=one(t["O"],i=i,j=j,part=part)
    d=one(a,field="overlap")
    return [x+" / "+y+" "+part,one(a,field="common")["n"],d["n"],d["loss"],b["dates"],b["tickers"],
            b["keys"],b["losses"],pp(b["loss_i"]),pp(b["loss_j"])]


def risk(t):
    out={}
    rows=[]
    for a in ("REF",*CENTERS):
        d=sub(t["days"],p=a)
        rows.append([a,*[show(D(one(d,field="year",key=y)["xs"])*WEIGHT,4) for y in range(2015,2022)]])
    out["years"]=render(["Книга",*map(str,range(2015,2022))],rows)
    rows=[]
    for a in ("REF",*CENTERS):
        d=sub(t["days"],p=a)
        h=[r for r in sub(t["hours"],p=a,field="h") if "-" not in r["key"]]
        z=one(d,field="all")
        silent=D(z["n"])-D(z["active"])
        rows.append([a,show(silent*100/D(z["n"]),3),
                     *[extrema(sub(d,field=k),"key",WEIGHT) for k in ("year","t","quarter","period","month")],
                     extrema(h,"key",WEIGHT)])
    out["worst"]=render(["Книга","Простой","Год","Бумага","Квартал","Период","Месяц","Час"],rows)
    rows=[]
    for a in ("REF",*CENTERS):
        ranks=sub(t["S"],i=NAMES.index(a))
        days=sub(t["loss_counts"],p=a)
        worst=max(integer(r["n"]) for r in days if D(r["dates"]))
        r=one(ranks,p=5)
        rows.append([a,str(worst),show(sum(D(x["dates"]) for x in days if int(x["n"])>=2),0),
                     show(r["removed"],0),show(D(r["top"])*WEIGHT,4),pp(r["share"],2),
                     *[show(D(one(ranks,p=pct)["k"])*WEIGHT,4) for pct in (1,5,10)]])
    out["concentration"]=render(["Книга","Макс. потерь","Дат ≥2","Снято 5%","Их net","% плюса",
                                  "K1","K5","K10"],rows)
    rows=[overlap(t,x,y,p) for x,y in combinations(("REF",*CENTERS),2) for p in ("R",)]
    out["overlap"]=render(["Пара","Общие","Риск","Два убытка","Одна бумага","Бумаг","Ключей","Два минуса",
                            "Левый","Правый"],rows)
    rows=[]
    for p in ("R",*BOTH):
        f=sub(t["P"],part=p)
        a,b=[sub(f,field=k) for k in ("common","overlap")]
        c=sub(t["O"],part=p)
        require(len(a)==len(b)==len(c)==300,"pair counts")
        rows.append([p,*[str(sum(D(r[k])>0 for r in group)) for group,k in
                          [(a,"n"),(b,"n"),(b,"loss"),(c,"dates"),(c,"losses")]],
                     *[show(total(group,k),0) for group,k in [(a,"n"),(b,"n"),(c,"dates"),(c,"loss_dates")]]])
    out["risk"]=render(["Часть","Активны","Вместе","Оба в минусе","Та же бумага","Оба на ней",
                        "Дат активны","Вместе","Имя","Минус"],rows)
    rows=[]
    for g in ("B7","B4"):
        for p in BOTH:
            for field in ("X","K"):
                f=sub(t["masks"],part=p,grid=g,metric=field,mask=0)
                om=sub(t["omissions"],part=p,metric=field,active=True)
                require(len(f)==31,"families")
                rows.append([g+" "+p+" "+field,f[0]["L"],
                            *[str(min(integer(r[k]) for r in f)) for k in ("n","nmax","holm","corrected")],
                            *[show(len(sub(om,axis=axis,change=True)),0) for axis in ("Y","P")]])
    out["corrections"]=render(["Сетка","L","Сырые","maxT","Холм","По N","Смен год","Смен бумага"],rows)
    rows=[]
    for a in CENTERS[3:]:
        for p in BOTH:
            f=sub(t["composition"],a=a,b="REF",part=p)
            rows.append([a+" "+p,*[show(one(f,group=k)["K"],4)
                         for k in ("only_a","only_b","common","rank","carry")],show(total(f,"K"),4)])
    out["deletion"]=render(["Книга","Только здесь","Только REF","Общие","Смена ранга","Хвост","ΔK"],rows)
    return out
