"""Signal opportunities, feasible rights, execution and control-conditioned D."""
from decimal import Decimal as D
from aggregate_s605 import BOTH,one,require
from check_totals import matching,total
from matched_keys import keys

STEPS={"A":"AU AD AJ AF","B":"BU BJ BF","C":"CM CX CY CF CG CS"}


def input_counts(t,a,part,code):
    signal=one(t["signals"],part=part,field="side_"+a,key=code)
    by=matching(t["support"],center=a,control="orientation",part=part)
    suffix="_plus" if code==2 else "_minus"
    groups=[]
    for group,key in (("right","raw_"),("buy","bought_")):
        x=one(by,group=group+suffix)
        require(signal[key+a]==x["keys"],"right or fill")
        groups.append("/".join(x[k] for k in ("keys","dates","tickers")))
    state=matching(t["state"],path=a,part=part,state="READY")
    observations=int(signal["keys"])
    require(len(state)<=1,"duplicate state")
    count=int(total(state,"n"))
    rights=int(signal["raw_"+a])
    trades=int(signal["bought_"+a])
    require(count>=observations>=rights>=trades>=0,"counts")
    return signal,count,groups


def signal_table(t,show,scaled,divided,render):
    rows=[]
    for a,items in STEPS.items():
        for part in BOTH:
            for code in (-2,2):
                signal,n,groups=input_counts(t,a,part,code)
                base=signal["keys"]
                raw=int(signal["raw_"+a])
                count=int(signal["bought_"+a])
                rows.append([a+" "+part+" "+str(code),show(n,0),show(base,0),
                            "/".join(signal["raw_"+x] for x in items.split()),*groups,
                            divided(raw*100,base,2),divided(count*100,raw,2),show(signal["net_"+a],4)])
    return render(["Путь и код","Готово","Исходно","Условия","Права","Входы","Права, %","Входы, %","net"],rows)


def amounts(row):
    return [row[k] for k in ("buys","dates","papers")]


def supported(t,show,render):
    count=[]
    money=[]
    instability=[]
    for r in keys(t):
        a,b,part=r["a"],r["control"],r["part"]
        label=a+"/"+b+" "+part
        s=one(t["sensitivity"],a=a,b=b,part=part,skip="all")
        groups=[]
        raw=[]
        for side in ("left","right"):
            u=matching(t["orientation"],a=a,b=b,part=part,side=side,orientation="all")
            before=one(u,stage="before")
            after=one(u,stage="kept")
            groups.append("/".join(amounts(before))+" → "+"/".join(amounts(after)))
            raw.append(D(before["mean"])*10000 if before["mean"] else None)
        contrast=raw[0]-raw[1] if all(x is not None for x in raw) else None
        count.append([label,*groups,s["cells"],s["weight"],show(contrast,4),
                      *[show(r[k],4) for k in ("m1","m2","D")]])
        money.append([label,*[show(r[k],4) for k in ("gn","gi","b","dv","fee","net","rf","xs")]])
        tests=matching(t["sensitivity"],a=a,b=b,part=part)
        changed=[]
        lost=[]
        for x in tests:
            if x["skip"]=="all":
                continue
            if x["original_sign"]!=s["original_sign"] and x["weight"]!="0":
                changed.append(x["skip"])
            if x["left_enough"]!="True" or x["right_enough"]!="True":
                lost.append(x["skip"])
        instability.append([label,str(len(tests)-1),str(len(lost)),str(len(changed)),
                            str(sum(r["stable"]=="False" for r in tests)),
                            str(sum(not r["original"] for r in tests))])
    return dict(matched=render(["D","Да","Нет","Ячеек","Вес","До","Да, б.п.","Нет, б.п.","D, б.п."],count),
                components=render(["D","Первый","Прочие","Тело","Выплаты","Плата","net","Ставка","X"],money),
                omissions=render(["D","Снятий","Недобор","Смена знака","Арифметика","Пусто"],instability))


def orientation(t,show,render):
    rows=[]
    for item in keys(t):
        a,b,part=item["a"],item["control"],item["part"]
        for side,label in (("left","да"),("right","нет")):
            z=matching(t["orientation"],a=a,b=b,part=part,side=side)
            def vector(stage,k):
                vals=[one(z,stage=stage,orientation=q)[k] for q in ("minus","plus","other")]
                return "/".join(show(v,0 if k=="buys" else 3) for v in vals)
            overall=one(z,stage="weighted",orientation="all")
            rows.append([a+"/"+b+" "+part+" "+label,
                vector("before","buys"),vector("lost","buys"),vector("weighted","mass"),
                vector("weighted","bp"),show(overall["h"],4),show(D(overall["loss"])*100,3)])
    return render(["Ориентации","До","Выбыло","Вес","Вклад, б.п.","h/w","Убытки"],rows)


def narrowing(t,show,render):
    rows=[]
    for a,b in (("C","CG"),("CG","CF"),("C","CS"),("C","CF")):
        for part in BOTH:
            for side,label in (("left","да"),("right","нет")):
                m=one(t["orientation"],a=a,b=b,part=part,side=side,orientation="all",stage="weighted")
                rows.append([a+"/"+b+" "+part+" "+label,*[show(m[k],4) for k in
                             ("old","new","delta_X","delta_Y","h")],show(m["bp"],4)])
    return render(["Подвыборка","d34/w","d46/w","X от M","Y от M","h/w","net, б.п."],rows)


def actions(t,show,scaled,divided,render):
    return dict(signals=signal_table(t,show,scaled,divided,render),orient=orientation(t,show,render),
                widths=narrowing(t,show,render),**supported(t,show,render))
