"""Generate and validate the printed R tables strictly from approved aggregates."""
from decimal import Decimal as D
import sys
from aggregate_s603 import HERE,one,published,NAMES,require,WEIGHT,screens,CENTERS
from check_totals import matching,total,EXPECTED,audit


def show(x,n=3):
    if x is None or x=="":
        return "—"
    if n==0:
        require(D(x)==int(D(x)),"whole")
        return f"{int(D(x)):,}".replace(","," ")
    text=f"{D(x):.{n}f}"
    if D(text)==0 and D(x)!=0:
        text=f"{D(x):.6f}"
    return text.replace(".",",").replace("-","−")


def render(header,rows):
    n=len(header)
    require(all(len(r)==n for r in rows),"columns")
    def line(v):
        return "| "+" | ".join(v)+" |"
    return "\n".join(line(r) for r in [header,["---"]+["---:"]*(n-1),*rows])


def tables(t):
    audit(t)
    money={p:one(t["C"],i=i,period="R") for i,p in enumerate(NAMES)}
    ranks={p:one(t["S"],i=i,p=5) for i,p in enumerate(NAMES)}
    flow={p:matching(t["time"],path=p) for p in NAMES}
    out={}
    rows=[]
    for p,r in flow.items():
        rows.append([p]+[show(v,0) for v in (total(r,"allowed"),total(r,"allowed")-total(r,"selected"),
                  total(r,"selected"),total(matching(r,own="div"),"n"),
                  total(r,"selected")-total(matching(r,own="div"),"n")-total(r,"filled"),
                  total(r,"filled"),total(r,"unclosed"))])
    out["execution"]=render(["Путь","Прав","Занято","Заявок","Запрет","Без открытия","Покупок","Осталось"],rows)
    rows=[]
    for name in CENTERS:
        for part in ("R1","R2"):
            item=one(t["matched"],center=name,part=part,exclusion="all")
            fields=[]
            for side in ("left","right"):
                counts=[]
                for prefix in ("all_",""):
                    counts.append("/".join(show(item[prefix+side+"_"+k],0) for k in ("buys","dates","papers")))
                fields.append(" → ".join(counts))
            rows.append([name+" "+part,*fields,show(item["cells"],0),show(item["weight"],0),
                         *[show(item[k],4) for k in ("m1","m2","D")]])
    out["matched"]=render(["Группа","Первая","Вторая","Ячеек","Вес","Первая, б.п.","Вторая, б.п.","D, б.п."],rows)
    rows=[]
    for a,b in EXPECTED[:13]:
        s=matching(t["support"],center=a,control=b,mandatory=True)
        rows.append([a+" / "+b,*[show(one(t["pairs"],a=a,b=b,part=part)[k],4)
                      for part in ("R1","R2") for k in ("delta_X","delta_K")],
                     show(min(int(r["dates"]) for r in s),0),show(min(int(r["tickers"]) for r in s),0)])
    out["contrasts"]=render(["Пара","ΔX R1","ΔK R1","ΔX R2","ΔK R2","Мин. дат","Мин. бумаг"],rows)
    rows=[]
    for p in NAMES:
        rows.append([p,*[show(D(money[p][k])*WEIGHT) for k in ("gross","fee","net","rf","xs")],
                     show(D(ranks[p]["k"])*WEIGHT),show(D(money[p]["limit"])*10000)])
    out["money"]=render(["Путь","До затрат","Комиссия","net","Ставка","X","K","Предел, б.п."],rows)
    rows=[]
    for p in NAMES:
        r=flow[p]
        rows.append([p,*[show(total(r,k)*WEIGHT) for k in ("paid_wait","gap","exit_gap")],
                  show(money[p]["u"],0),show(D(money[p]["xs"])*10000/total(r,"filled"),4)])
    out["wait"]=render(["Путь","До открытия","Разрыв входа","Разрыв выхода","Оборот","X на вход, б.п."],rows)
    rows=[]
    gates=screens(t)
    for p in ("CTRL",*NAMES):
        r=one(t["scores"],p=p,view="normalized_cut_fullraw" if p=="CTRL" else "primary")
        tests=["—","—"]
        if p!="CTRL":
            screen=one(gates,name=p)
            tests=[str(5-len(screen["primary"].split())),str(4-len(screen["goals"].split()))]
        rows.append([p,*[show(r[k],n) for k,n in zip(("sharpe_ew","dohodnost_pct","prosadka_pct",
                    "dolya_pribylnyh_dnej_pct","mera","without_best5","ekspoziciya_pct"),(3,3,3,3,6,5,3))],*tests])
    out["scores"]=render(["Путь","Sharpe","Год","DD","Дни","Мера","W5","Участие","Из 5","Из 4"],rows)
    rows=[]
    for p in NAMES:
        rows.append([p,*[show(D(one(t["days"],p=p,field="year",key=y)["xs"])*WEIGHT) for y in range(2015,2022)]])
    out["years"]=render(["Путь"]+list(map(str,range(2015,2022))),rows)
    rows=[]
    for p in NAMES:
        q=matching(t["quantiles"],p=p,field="all")
        rows.append([p,*[show(D(one(q,measure="net")[k])*100,4) for k in ("mean","q10","median","q90")],
                   *[show(D(one(q,measure=k)["median"])*100,4) for k in ("lo","hi","evening","first")]])
    out["trades"]=render(["Путь","Среднее","10%","Медиана","90%","MAE","MFE","Вечер","К утру"],rows)
    rows=[]
    for i,p in enumerate(NAMES):
        rows.append([p,*[show(D(one(t["S"],i=i,p=k)["k"])*WEIGHT) for k in (1,5,10)],
                     show(ranks[p]["removed"],0),show(D(ranks[p]["share"])*100,2)])
    out["top"]=render(["Путь","K1","K5","K10","Снято 5%","Доля, %"],rows)
    rows=[]
    for a,b in [("REF",k) for k in ("ALL","BOUNCE","A","B","C")]+[
            ("EARLY","A"),("UPPER","B"),("BASE","C"),("EQ","C"),("A","B"),("A","C"),("B","C")]:
        x=matching(t["P"],i=NAMES.index(a),j=NAMES.index(b),part="R")
        rows.append([a+" / "+b,*[show(one(x,field=f)[k],3 if k=="corr" else 0)
                   for f,keys in (("net",["corr"]),("common",["n","corr"]),("overlap",["n","corr","loss"]))
                   for k in keys]])
    out["risk"]=render(["Пара","Все","Дней вместе","Корр.","Пересечение","Корр.","Двойной убыток"],rows)
    rows=[]
    for a,b in [("A","EARLY"),("B","UPPER"),("C","BASE"),("C","EQ")]:
        r=matching(t["causes"],a=a,b=b)
        cells=[]
        for group,side in (("common","a"),("a_permit","a"),("b_permit","b"),("a_free","a"),("b_free","b")):
            q=matching(r,group=group)
            cells.append(show(total(q,"entries_"+side),0)+" / "+show(total(q,"net_"+side)))
        require(not [x for x in r if x["group"] in {"a_fill","b_fill","other_grid"}],"unknown cause")
        rows.append([a+" / "+b,*cells])
    out["cause"]=render(["Пара","Общие","Право слева","Право справа","Свободна слева","Свободна справа"],rows)
    rows=[]
    for p in NAMES:
        r=one(t["days"],p=p,field="all")
        rows.append([p]+[show(D(r[k])*WEIGHT) for k in ("gn","gi","b","dv")]+
                    [show(r["active_dates"],0),show(total([v for v in matching(t["loss_counts"],p=p)
                         if int(v["n"])>=3],"dates"),0),show(one(t["trades"],p=p,field="all")["turn"],0)])
    out["activity"]=render(["Путь","Первый","Прочие","Тело","Выплаты","Активных дат","Потери ≥3","Смена знака"],rows)
    return out


if __name__=="__main__":
    data=published()
    output=tables(data)
    if sys.argv[1:]==["verify"]:
        reports=[(HERE/name).read_text() for name in ("REPORT.md","REVISION.md")]
        for name,value in output.items():
            require(sum(r.count(value) for r in reports)==1,name)
        print(len(output),sum((len(x.splitlines())-2)*(x.splitlines()[0].count("|")-2)
                              for x in output.values()))
    else:
        for name in sys.argv[1:] or output:
            print(name,output[name],sep="\n",end="\n\n")
