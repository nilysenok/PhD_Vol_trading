"""Format only the peer receipt. All rates in the calculations are taken from aggregates."""
from collections import Counter
from itertools import product
from model_s507 import PARTS,MAIN,WEIGHT,check,same,pairings


def show(x,scale=100):
    if x is None:
        return "—"
    if abs(x*scale)<.00005:
        return "0"
    return format(scale*x,"+.4f").replace("-", "−").replace(".",",")


def table(titles,rows,count):
    fields=titles.split(" / ")
    seq=list(rows)
    check(len(seq)==count and all(len(row)==len(fields) for row in seq),"table format")
    lines=[fields,["---"]*len(fields),*seq]
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in lines)


def verdict(r):
    a=sorted(r["stages"],key=lambda row:(row[0][-1],row[0],row[1]))
    yes=lambda v:"—" if v is None else "да" if v else "нет"
    def iter_rows():
        for p,t,decision,n,d,m,pr,ev,missing,failed,low,unstable,rejected in a:
            yield [p,t,n,yes(d),yes(pr),yes(ev),yes(m),missing or "—",failed or "—",
                   rejected,low,unstable,decision]
    title="Книга / Часть / n дня / День / Главная / Вечер / Деньги / Нет покупок / Провал / D≤0 / Мало / Спор / Итог"
    return table(title,iter_rows(),12)


def sizes(r):
    def iter_rows():
        for p,t,n,g,fee,rf,net,xs,exp,k in r["sizes"]:
            if t!="R":
                continue
            same(g-fee,net,"slot net")
            same(net-rf,xs,"slot X")
            u=17*10000/(n*float(WEIGHT)) if n else 0
            yield [p,int(n),*[show(x) for x in (g,fee,rf,net,xs,k)],*[show(x,u) if n else "—" for x in (g,fee,net,xs)]]
    return table("Книга / Входы / Вал / Плата / Финанс. / net / X / K / Вал₁ / Плата₁ / net₁ / X₁",iter_rows(),7)


def comparisons(r):
    def iter_rows():
        seen=set()
        for p,b,t,g,s,n,x,k,c,fr,q,sn,sx in r["comparisons"]:
            if t!="R":
                continue
            seen.add((p,b))
            same(g+s,n,"gross + saved")
            if fr is not None:
                same(fr+q,n,"frequency and quality")
            yield [p,b,*[show(y) for y in (g,s,n,x,k,fr,q,sn,sx)]]
        check(seen==pairings()[0],"all 25")
    return table("Книга / База / Δвал / Экономия / Δnet / ΔX / ΔK / Частота / На сделку / Δnet* / ΔX*",iter_rows(),25)


def evening(r):
    diffs={(p,b,t):(n,k) for p,b,t,g,s,n,x,k,*_ in r["comparisons"]}
    def iter_rows():
        for p,t,nd,nn,gd,gn,fd,fn,day,night,kd,kn,carry in r["evening"]:
            net,k=diffs[p,"E_REF",t]
            same(day+night+carry,net,"evening change")
            same(kd+kn,k,"evening rank")
            same(gd-fd,day,"day cost")
            same(gn-fn,night,"night cost")
            yield [p,t,int(nd),int(nn),*[show(x) for x in (day,night,carry,net,kd,kn,k)]]
    return table("Книга / Часть / Входы дня / Δвечеров / День / Δвечер / Перенос / Δnet / K дня / ΔK вечера / ΔK",iter_rows(),6)


def support(r):
    s=r["contrasts"]["signs"]
    def iter_rows():
        for p,t in product(("A","B","C","E_A","E_B","E_C"),PARTS):
            z=[row for row in s if row[0][:-2]==p and row[1]==t and row[2]]
            valid=[row for row in z if row[3]=="SUPPORTED"]
            paired=[row for row in valid if row[13]=="SUPPORTED"]
            pos=[row for row in valid if row[9]==1]
            yield [p,t,len(z),sum(not x[4] for x in z),len(valid),len(pos),sum(x[16]>0 for x in pos),
                   sum(x[9]!=x[10] or x[9]!=x[11] for x in valid),
                   len(paired),sum(x[9]!=x[14] for x in paired)]
    return table("Книга / Часть / Обяз. / W=0 / Достат. / D+ / D+ и μ₁>0 / Разные знаки / Обе / Смена",iter_rows(),12)


def outcomes(r):
    rows=r["contrasts"]["signs"]
    def iter_rows():
        for p,t,required,status,w,d0,d1,i0,i1,sign,fresh,exact,wc,stc,sc,m0,m1,effect in rows:
            if status=="SUPPORTED" and not p.startswith("E_"):
                yield [p,t,w,d0,d1,i0,i1,show(m0,1),show(m1,1),show(effect,10000),
                       wc,"да" if stc=="SUPPORTED" else "нет"]
    return table("Пара / Часть / W / Дат₀ / Дат₁ / Бумаг₀ / Бумаг₁ / μ₀ / μ₁ / D / W полн. / Достат.",iter_rows(),
                 sum(x[3]=="SUPPORTED" and not x[0].startswith("E_") for x in rows))


def signs(r):
    rows=r["contrasts"]["signs"]
    check(len(rows)==len({(x[0],x[1]) for x in rows})==80,"matched keys")
    for x in rows:
        if x[4]:
            same((x[16]-x[15])/10000,x[17],"D direction")
            check(x[9]==int(x[17]>0)-int(x[17]<0),"stable printed sign")
        else:
            check(all(x[j] is None for j in (9,10,11,15,16,17)),"no effect")
        check((x[14] is None)==(x[12]==0),"complete mass")
    def iter_rows():
        for label,j,k in (("Основные окна",3,9),("Полные окна",13,14)):
            for status,caption in (("SUPPORTED","Достаточно"),("INSUFFICIENT","Мало")):
                subset=[x for x in rows if x[j]==status]
                frequencies=Counter(x[k] for x in subset)
                check(set(frequencies)<={1,-1,0,None},"sign grid")
                check(len(subset)==r["contrasts"]["counts"]["support" if j==3 else "complete"].get(status,0),
                      "status counts")
                yield [label,caption,len(subset),*[frequencies[t] for t in (1,-1,0,None)]]
    return table("Выборка / Охват / Строки / D>0 / D<0 / D=0 / Нет D",iter_rows(),4)


def extras(r):
    books={x[0]:x[-1] for x in r["points"]}
    sizes={(x[0],x[1]):x for x in r["sizes"]}
    pairs={(x[0],x[1],x[2]):x for x in r["comparisons"]}
    def iter_rows():
        for p,b in MAIN.items():
            n=pairs[p,b,"R"]
            delta=pairs["E_"+p,"E_REF","R"]
            day,ref,combined=[sizes[k,"R"] for k in (p,"E_REF","E_"+p)]
            joint=day[5]+ref[5]-combined[5]
            same(delta[6]-delta[5],ref[5]-combined[5],"change in funding")
            yield [p,b,books[p],books[b],show(n[4]/n[5],100) if n[5] else "—",show(joint),
                   show(delta[7]-day[9]),show(day[9]),show(delta[7])]
    return table("Книга / База / n / n базы / Доля платы, % / Финанс. / Разница K / K дня / ΔK к вечеру",iter_rows(),3)


def masks(r):
    def iter_rows():
        for p,n,count,mx,raw,maximum,holm,search,binary in r["masks"]:
            check(1<=count<=mx<=n and n in (16,128),"sign tests")
            same(raw,count/n,"raw rate")
            same(maximum,mx/n,"adjusted rate")
            yield [p,n,count,mx,*[str(x).replace(".",",") for x in (raw,maximum,holm,search)],binary]
    return table("Книга / Маски / Хвост / Общий / p / maxT / Holm / Поиск / Разряды",iter_rows(),6)


def make(r):
    panels={f.__name__:f(r) for f in (verdict,sizes,comparisons,extras,evening,signs,support,outcomes,masks)}
    z=r["contrasts"]["signs"]
    diffs=[row for row in r["comparisons"] if row[1]=="E_REF"]
    check(len(diffs)==9,"comparison grid")
    facts=dict(brackets=r["dates"],final=r["combined"],counts=r["contrasts"]["counts"],
               versus=[sum(row[k] is not None and row[k]<0 for row in diffs) for k in (5,6,7,11,12)],
               conflicts=sum(x[9]!=x[10] or x[9]!=x[11] for x in z if x[4]),
               full_changes=[x[:15] for x in z if x[4] and x[12] and x[9]!=x[14]],
               power_changes=[x[:15] for x in z if x[3]!=x[13]],
               negative=[sum(x[k]<0 for x in r["sizes"] if x[0] in MAIN and x[1] in PARTS) for k in (6,7)],
               evening_max=max(abs(x[k]) for x in r["evening"] for k in (3,5,7,9,12)),
               all_tested=len(z),load_missing=sum(row[11] is None or row[12] is None for row in diffs),duplicates=0)
    for x in z:
        if x[0].startswith("E_"):
            continue
        other=next(a for a in z if a[0]=="E_"+x[0] and a[1]==x[1])
        facts["duplicates"]+=int(x[1:15]==other[1:15])
    return panels,facts
