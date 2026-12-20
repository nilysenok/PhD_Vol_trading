"""Printed execution evidence. Mark incomplete intervals explicitly and reconcile with the full book."""
from decimal import Decimal as D
from aggregate_s604 import one,NAMES,BOTH,require
from check_totals import matching,total,EXITS


def earned(rows):
    return total(rows,"hold")+total(rows,"delay")+total(rows,"dividends")-total(rows,"commission")


def segments(t,p):
    x=matching(t["time"],path=p)
    day=matching(x,session="DAY")
    night=matching(x,session="NIGHT")
    require(len(x)==len(day)+len(night),"sessions")
    r=D(one(t["days"],field="all",p=p)["net"])
    require(abs(earned(day)+earned(night)-r)<D("2e-10"),"hold and sale")
    return day,night


def remaining(rows):
    r=matching(rows,field="move")
    classes=[total(matching(rows,field="fee_band",key=k),"n") for k in ("through","thin","spare")]
    require(sum(classes)==total(r,"n"),"distance classes")
    require(all(D(x["spare"])<=D(x["known"]) and D(x["spare"])<=D(x["positive"]) for x in r),
            "claim with missing observation")
    require(total(r,"opened_through")==classes[0] and total(r,"positive")==classes[2],"fee comparison")
    return classes


def evidence(t,show,scaled,divided,render):
    def counts(values):
        return "/".join(show(q,0) for q in values)
    out={}
    rows=[]
    for p in NAMES:
        day,night=segments(t,p)
        x=day+night
        nums=(total(x,"delayed"),total(x,"zero_v"),total(x,"over6"),total(x,"over6_open"),
              total(x,"other_horizon"))
        rows.append([p,counts(nums),*[scaled(total(x,k)) for k in ("hold","delay","dividends","commission")],
                     scaled(earned(day)) if day else "—",scaled(earned(night)) if night else "—"])
    out["holding"]=render(["Книга","Сроки","Удержание","До продажи","Выплаты","Плата","День","Вечер"],rows)
    rows=[]
    for a,h in EXITS:
        for p in (a,h):
            x=matching(t["motion"],p=p)
            bands=remaining(x)
            m=matching(x,field="move")
            values=[total(m,k) for k in ("prior","at_confirm","later_high","later_close","wait_high",
                                           "wait_close","wait_loss","wait_break","opened_under")]
            n=total(m,"n")
            require(n==total(matching(t["time"],path=p,session="DAY"),"filled"),"motion entries")
            counts2=[n-total(m,"known"),total(m,"spare"),total(m,"day_kept")]
            rows.append([p,counts(bands),counts(values[:4]),counts(values[4:]),counts(counts2),
                         divided(total(m,"below"),n) if p.endswith("C") else "—"])
    out["before"]=render(["Книга","К цене","Сигнал","Ожидание","Неполнота и запас","До опоры"],rows)
    rows=[]
    for p in NAMES[12:]:
        r=matching(t["causes"],a=p,b="REF",session="NIGHT")
        flow=matching(t["time"],path=p,session="NIGHT")
        why=matching(t["priority"],path=p,session="NIGHT")
        blocks=[r for r in why if r["reasons"] not in ("selected","none")]
        require(total(blocks,"n")==total(flow,"allowed")-total(flow,"selected"),"blocked night")
        reasons=[total([q for q in blocks if k in q["reasons"].split("+")],"n")
                 for k in ("live_day","sold","submitted","prior")]
        chain=[total(matching(r,group="only_b",chain=k),"n") for k in ("start","consequence","held","unaffected")]
        require(sum(chain)==total(matching(r,group="only_b"),"n"),"night lost")
        rows.append([p,counts([total(flow,k) for k in ("allowed","selected","filled")]),
                     counts(reasons),
                     counts(chain),show(total(matching(r,group="unfilled"),"n"),0)])
    out["held"]=render(["Книга","Право и исполнение","Препятствия","Потери вечера","Обе без покупки"],rows)
    rows=[]
    for a,b in EXITS:
        for part in BOTH:
            v=matching(t["acceleration"],a=a,b=b,part=part)
            r=matching(v,observed="True")
            s=one(t["direct"],test="early",exclusion="prefix",p=a,part=part)
            d=one(t["direct"],test="early",exclusion="all",p=a,part=part)
            stages=("open","no_signal","same_sale","earlier")
            qty=[total(matching(v,status=k),"n") for k in stages]
            require(sum(qty)==D(s["count"]) and qty[-1]>=D(d["count"]),"censored exits")
            values=[total(r,k)-total(r,k+"_passive") for k in ("hold","delay","dividends","commission")]
            require(abs(sum(values[:3])-values[-1]-D(d["net"] or 0))<D("2e-10"),"realized sale")
            rows.append([a+" "+part,counts(qty),scaled(s["net"],4),
                         *([scaled(x,4) for x in values] if int(d["count"]) else ["—"]*4)])
    out["resolved"]=render(["Книга","Статусы","Все общие","Δ к решению","Δ ожидания","Δ выплат","Δ плат"],rows)
    return out
