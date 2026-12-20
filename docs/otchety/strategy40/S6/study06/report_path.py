"""Denominators and execution on the common morning schedule."""
from report_numbers import show,render,div,sub,total,one,CENTERS,BOTH,D,pp,NAMES,require


def counts(r):
    return "/".join(show(r[k],0) for k in ("n","dates","papers"))


def path(t):
    out={}
    rows=[]
    for p in BOTH:
        tr=sub(t["calendar"],part=p)
        for k in ("all","no_market","different_prior","six_missing","current_hole","zero","zone_flat",
                  "range_flat","prior_not_full","weekend_prior","pre_session","extra_close","ready"):
            rows.append([p+" "+k,*[show(one(tr,kind="overlap",reason=k)[j],0) for j in ("n","dates","papers")]])
    out["calendar"]=render(["Признак","Ключей","Дат","Бумаг"],rows)
    rows=[]
    for a in CENTERS:
        for p in BOTH:
            selection=sub(t["funnel"],path=a,part=p)
            rows.append([a+" "+p,*[counts(one(selection,stage=k)) for k in
                                 ("right","submitted","buy","sold","prompt")]])
    out["funnel"]=render(["День","Право","Подача","Вход","Продажа","В срок"],rows)
    rows=[]
    for a in "ABC":
        for p in BOTH:
            f=sub(t["funnel"],path=a,part=p)
            for x in f:
                if x["stage"]=="right":
                    break
                rows.append([a+" "+p+" "+x["stage"],counts(x),
                             *[pp(x[k],2) for k in ("share_n","share_dates","share_papers","base_n")]])
    out["selection"]=render(["Шаг","Осталось","Ключи","Даты","Бумаги","Ко всем"],rows)
    rows=[]
    for a in CENTERS:
        tags={"A":"below_L_open fell_later gap","B":"j8 H_lt_P H_eq_P H_gt_P",
              "C":"g_u late_r below_r moving_k moving_r"}[a[-1]].split()
        for p in BOTH:
            z=sub(t["events"],path=a,part=p,stage="buy")
            rows.append([a+" "+p,*[show(one(z,category=k)["n"],0)
                         for k in ("no_9","simultaneous_ABC")]," / ".join(one(z,category=k)["n"] for k in tags)])
    out["events"]=render(["Книга","Нет места 9","Все три","Случаи по правилу"],rows)
    rows=[]
    for a in CENTERS:
        for p in BOTH:
            x=sub(t["price"],path=a,part=p)
            legs="closing before_open open_gap first last waiting entry_gap".split()
            billed=one(t["amounts"],path=a,part=p,group="DAY")
            n=billed["buys"]
            r=[one(x,leg=k) for k in legs]
            require(all(D(z["n"])==D(n) for z in r),"entry clock")
            cum=total(r,"sum") if D(n) else None
            rows.append([a+" "+p,*[div(z["sum"],n,10000) for z in r],div(cum,n,10000),show(billed["unit"])])
    out["price"]=render(["Книга","C° к P","К предторгам","К O","К C₂","К C₈","До входного бара",
                          "Разрыв","До покупки","После"],rows)
    rows=[]
    for a in ("C","E_C"):
        for p in BOTH:
            x=sub(t["price"],path=a,part=p)
            v=[one(x,leg=k) for k in ("o_g","g_u","u_k","k_r","r_last")]
            rows.append([a+" "+p,*[r["n"]+" / "+div(r["sum"],r["n"],10000) for r in v]])
    out["return"]=render(["Книга","O к g","g к u","u к k","k к r","r к C₈"],rows)
    rows=[]
    for a in CENTERS:
        for p in BOTH:
            x=sub(t["price"],path=a,part=p)
            values=[]
            for key in ("L","U","H","F","P","W8"):
                v=[one(x,leg=k+"_"+key) for k in ("decision","entry")]
                values.append(" / ".join(div(r["sum"],r["n"],10000,2) for r in v))
            rows.append([a+" "+p,*values])
    out["levels"]=render(["Книга","L","U","H","F","P","W₈"],rows)
    return out


def clock(t):
    rows=[]
    for a in ("B","E_B"):
        for b in ("RH","BZ"):
            for p in BOTH:
                entry=dict(a=a,control=("E_" if a.startswith("E_") else "")+b,part=p)
                for side in ("left","right"):
                    r=sub(t["boundaries"],**entry,side=side)
                    seq=[]
                    for stage in ("before","kept","weighted"):
                        for tag in ("earlier","j8"):
                            item=one(r,stage=stage,tag=tag)
                            seq.append(show(item["mass"],2) if stage=="weighted" else
                                       "/".join(show(item[k],0) for k in ("buys","dates","papers")))
                    rows.append([a+" / "+entry["control"]+" "+p+(" да" if side=="left" else " нет"),*seq])
    out={"breaks":render(["Пара","До <8","До 8","Общие <8","Общие 8","Вес <8","Вес 8"],rows)}
    rows=[]
    for a in NAMES:
        for session in (["NIGHT"] if a=="REF" else ["DAY","NIGHT"] if a.startswith("E_") else ["DAY"]):
            s=sub(t["time"],path=a,session=session)
            rows.append([a+" "+session,*[show(v,0) for v in (total(s,"allowed"),
                total(s,"allowed")-total(s,"selected"),total(s,"selected"),
                *(total(sub(s,own=k),"n") for k in ("div","expired","pending")),
                total(s,"filled"),total(s,"zero_v"),total(s,"unclosed"))]])
    out["orders"]=render(["Книга","Прав","Отказ","Подач","Запрет","Истёк","Ожидание","Вход",
                           "V=0","Осталось"],rows)
    rows=[]
    for a in CENTERS:
        for p in BOTH:
            s=sub(t["sales"],path=a,part=p)
            entry=[sub(s,sale=k) for k in ("prompt","before_1750","from_1750","next","censored")]
            rows.append([a+" "+p,*[show(total(g,"buys"),0) for g in entry],
                         *[pp(total(g,"net")) for g in entry[1:]]])
    out["sales"]=render(["День","В срок","До 17:50","С 17:50","Позже","Осталось",
                          "net до","net с","net позже","Оценка"],rows)
    return out
