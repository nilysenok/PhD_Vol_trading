"""Mechanisms on observed executions only. Values at entry and financial dates stay separate."""
from decimal import Decimal as D
from aggregate_s604 import one,NAMES,ACTIVE,require,WEIGHT,BOTH
from check_totals import matching,total,EXPECTED,EXITS


def evening(t,p):
    r=matching(t["causes"],a=p,b="REF",session="NIGHT")
    use={"only_a","only_b","same","changed_entry","changed_exit"}
    part=lambda k:matching(r,group=k)
    hold=matching(t["time"],path=p,session="DAY")
    day=total(hold,"hold")+total(hold,"delay")+total(hold,"dividends")-total(hold,"commission")
    minus=total(part("only_b"),"net_b")
    plus=total(part("only_a"),"net_a")
    other=[z for z in r if z["group"] not in {"only_a","only_b","same"}]
    changed=total(other,"net_a")-total(other,"net_b")
    out=day+plus-minus+changed
    def money(k):
        return D(one(t["days"],field="all",p=k)["net"])
    require(abs(out-money(p)+money("REF"))<D("2e-10"),"day and night reconciliation")
    require(total([x for x in r if x["group"] in use-{"only_a"}],"n")==
            total(matching(t["time"],path="REF"),"filled"),"night reference")
    return [total(part(k),"n") for k in ("same","only_b","only_a")],(day,minus,plus,changed,out,out-money(p[2:]))


def flips(group,main):
    seen=[r for r in group if r["exclusion"] not in {"all","prefix"}]
    defined=[r for r in seen if r["sign"]]
    if not main["sign"]:
        return "—"
    return f'{sum(D(r["sign"])!=D(main["sign"]) for r in defined)}/{len(defined)}'


def motion(t,p,part):
    r=matching(t["motion"],p=p,part=part,field="move")
    n=total(r,"n")
    bins=[total(matching(r,key=k),"n") for k in ("confirm","later","waiting","at_open","uncertain","none")]
    require(sum(bins)==n,"unrecognized motion")
    averages=[total(r,k) for k in ("before","delay","after_fee")]
    require(abs(averages[0]-averages[1]-10*n-averages[2])<D("1e-8")*(n+1),"target balance")
    return n,bins,averages


def actions(t,show,scaled,divided,render):
    out={}
    rows=[]
    for p in NAMES[12:]:
        counts,values=evening(t,p)
        rows.append([p,*[show(z,0) for z in counts],*[scaled(z,4) for z in values]])
    out["night"]=render(["Книга","Совпало","Ушло","Новых","День","Ушло, net","Новых, net",
                         "Прочее","К REF","К сумме"],rows)
    rows=[]
    m=[]
    clean=[]
    for p,h in EXITS:
        for part in BOTH:
            label=p+" "+part
            q=matching(t["direct"],p=p,part=part)
            pre=one(q,test="early",exclusion="prefix")
            early=one(q,test="early",exclusion="all")
            margin=one(q,test="margin",exclusion="all")
            same=matching(t["acceleration"],a=p,b=h,part=part,status="same_sale")
            money=one(t["pairs"],a=p,b=h,part=part)
            counts=(pre["count"],total(same,"n"),*[early[k] for k in ("count","dates","papers")])
            rows.append([label,*[show(x,0) for x in counts],scaled(early["net"],4),
                         show(money["delta_net"],4),flips(matching(q,test="early"),early)])
            n,bins,averages=motion(t,p,part)
            m.append([label,show(n,0),"/".join(show(z,0) for z in bins),
                      *[divided(v,n,2) for v in averages],show(margin["count"],0),show(margin["eligible"],0),
                      scaled(margin["net"],4),flips(matching(q,test="margin"),margin)])
            r=one(t["clean"],p=p,part=part)
            clean.append([label,show(r["discarded"],0),*[scaled(r[k],4) for k in ("net","forced","carry","clean")]])
    out["early"]=render(["Книга","Общих","Одна продажа","Ускорено","Дат","Бумаг","Прямой Δnet","Весь Δnet","Смен"],rows)
    out["distance"]=render(["Книга","Входов","Проходы","До","Ожидание","Остаток","Запас","Закрыто","net","Смен"],m)
    out["clean"]=render(["Книга","Исключено","net","Перенос","Хвост","Без переноса"],clean)
    rows=[]
    for a,b in EXPECTED:
        if (a,b) not in EXITS and b in ("Q","E_Q"):
            continue
        r=matching(t["composition"],a=a,b=b)
        left=total(matching(r,group="only_a"),"net")
        right=total(matching(r,group="only_b"),"net")
        sale=total([x for x in r if x["group"].startswith("sale")],"net")
        rank=[x for x in r if x["group"].endswith("_rank")]
        values=left,right,sale,total(matching(r,group="carry"),"net"),total(r,"net"),total(rank,"K")-total(rank,"net"),total(r,"K")
        rows.append([a+" / "+b,*[show(x,4) for x in values]])
    out["composition"]=render(["Пара","Только слева","Только справа","Выход","Хвост","Δnet","Смена снятия","ΔK"],rows)
    return out
