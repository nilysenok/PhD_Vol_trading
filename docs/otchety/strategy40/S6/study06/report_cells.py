"""Prespecified causal restrictions and weighted concentration. No new cuts."""
from collections import defaultdict
from report_numbers import show,render,sub,total,one,CENTERS,BOTH,D,pp,NAMES,require,integer,CONDITIONAL


def support(r):
    return min(integer(r[s+"_dates"]) for s in ("left","right"))>=20 and min(
        integer(r[s+"_papers"]) for s in ("left","right"))>=5


def mass_summary(cells):
    by=defaultdict(int)
    for r in cells:
        if integer(r["weight"]):
            by[r["ticker"]]+=integer(r["weight"])
    total_mass=sum(by.values())
    if not total_mass:
        return ["—"]*4
    top=min(by,key=lambda t:(-by[t],t))
    equivalent=D(total_mass)**2/sum(m*m for m in by.values())
    return [str(total_mass),top,pp(D(by[top])/total_mass,2),show(equivalent,2)]


def marked(rows,stage,tag,key):
    t=sub(rows,tag=tag,stage=stage)
    return t[0][key] if t else ("0" if key!="net" else "")


def cells(t):
    concentration=[]
    timing=[]
    bounds=[]
    free=[]
    for a,b in CONDITIONAL:
        for p in BOTH:
            key=dict(a=a,control=b,part=p)
            series=sub(t["sensitivity"],**key)
            base=one(series,omission="all")
            subset=[r for r in series if r["omission"]!="all"]
            amounts=sub(t["strata"],side="left",**key)
            title=a+" / "+b+" "+p
            values=[D(r["original"]) for r in subset if r["original"]]
            concentration.append([title,*mass_summary(amounts),
                str(sum(support(r) for r in subset))+"/"+str(len(subset)),
                show(min(values,default=None),4),show(max(values,default=None),4),
                str(sum(r["original_sign"]!=base["original_sign"] for r in subset if r["original_sign"]))])
            for s,l in (("left"," да"),("right"," нет")):
                r=sub(t["boundaries"],side=s,**key)
                def keep(tags):
                    return [" / ".join(marked(r,stage,tag,"buys") for stage in ("before","kept")) for tag in tags]
                free.append([title+l,*keep(["free","blocked","O_lt_P","O_eq_P","O_gt_P","inside","outside"])])
                if a[-1]=="B":
                    parts=[]
                    for stage in ("before","kept","weighted"):
                        for tag in ("earlier","j8"):
                            val=one(r,stage=stage,tag=tag)
                            parts.append(show(val["net"],3))
                    timing.append([title+l,*parts])
                if s=="right":
                    tags={"A":["H_le_L","F_ge_L"],"B":["H_ge_U","j8"],"C":["g_eq_u","r_at_end"]}[a[-1]]
                    bounds.append([title,*keep(tags)])
    out={"conditional_risk":render(["Пара","Масса","Макс.","Доля, %","Экв. бумаг","Охват изъятий",
                                    "Мин. D","Макс. D","Смен"],concentration),
         "earlier":render(["Пара","До <8","До 8","Общие <8","Общие 8","Вес <8","Вес 8"],timing),
         "bounds":render(["Пара","Первое условие","Второе условие"],bounds),
         "free":render(["Пара","Свободно","Занято","O<P","O=P","O>P","Внутри","Снаружи"],free)}
    rows=[]
    for a in ("C","E_C"):
        for p in BOTH:
            states=sub(t["events"],path=a,part=p)
            line=[a+" "+p]
            for step in ("right","submitted","buy"):
                vals=[]
                for name in ("only_C_H_lt_P","only_C_H_eq_P","only_C_H_gt_P"):
                    r=sub(states,stage=step,category=name)
                    vals.append(str(integer(total(r,"n"))))
                require(vals[:2]==["0","0"],"necessary T")
                line.append(" / ".join(vals))
            rows.append(line)
    out["forced"]=render(["Только C","Право","Подача","Вход"],rows)
    return out
