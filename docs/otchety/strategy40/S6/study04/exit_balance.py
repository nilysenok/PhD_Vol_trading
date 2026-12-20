"""Reconcile early exits and the opportunity cost of displaced evening campaigns."""
import sys
from decimal import Decimal as D

from aggregate_s604 import HERE, one, require, WEIGHT, published
from check_totals import matching, total, EXITS
from report_actions import evening
from report_numbers import render, show


def close(a,b):
    require(abs(a-b)<D("2e-10"),"exit attribution")


def cost(t):
    def net(path):
        return D(one(t["days"],field="all",p=path)["net"])

    rows=[]
    for a,h in EXITS:
        if not a.startswith("E_"):
            continue
        direct=matching(t["direct"],p=a,test="early",exclusion="all")
        n=total(direct,"count")
        require(n>0 and len(direct)==2 and all(r["enough"]=="True" for r in direct),"earlier support")
        before=net("REF")-net(h)
        realized=total(direct,"net")
        # A change in the evening composition or in the day prefix would break this identity.
        ca,da=evening(t,a)
        ch,dh=evening(t,h)
        require(ca==ch,"night counts")
        for j in (1,2,3):
            close(da[j],dh[j])
        close(da[0]-dh[0],realized)
        close(net(a)-net(h),realized)
        close(before-realized,net("REF")-net(a))
        rows.append([a,show(n,0),show(before*WEIGHT,4),show(realized*WEIGHT,4),
                     *[show(x*10000/n,4) for x in (before,realized,before-realized)]])
    return render(["Книга","Продаж раньше","Дефицит E_H","Δnet","Нужно","Получено","Недостало"],rows)


def reversal(t):
    changes=[]
    for r in t["pairs"]:
        x=D(r["delta_net"])
        if x*D(r["delta_K"])<0 or x*D(r["delta_X"])<0:
            changes.append((r["a"],r["b"],r["part"]))
    require(changes==[("E_A","E_HA","R1")],"reversal case")
    a,b,part=changes[0]
    f=one(t["pairs"],a=a,b=b,part=part)
    q=matching(t["composition"],a=a,b=b,part=part)
    v=[one(t["days"],p=p,field="part",key=part) for p in (a,b)]
    def diff(key):
        return (D(v[0][key])-D(v[1][key]))*WEIGHT

    for key in ("gn","dv","fee"):
        close(diff(key),D(0))
    close(diff("net"),diff("gi")+diff("b"))
    close(diff("net")-diff("rf"),D(f["delta_X"]))
    close(diff("net"),D(f["delta_net"]))
    cap=D(f["delta_K"])-diff("net")
    rows=[]
    values=[]
    for group in ("sale_rank","common_rank","sale","common"):
        r=one(q,group=group)
        x,k=D(r["net"]),D(r["K"])
        values.append(k-x)
        rows.append([group,r["n"],show(x,6),show(k,6),show(k-x,6)])
    close(cap,sum(values))
    rows.append(["Всего",show(total(q,"n"),0),show(diff("net"),6),show(f["delta_K"],6),show(cap,6)])
    return render(["Группа","Число","Δnet","ΔK","ΔK − Δnet"],rows)


if __name__=="__main__":
    data=published()
    for table in (cost(data),reversal(data)):
        if sys.argv[1:]==["verify"]:
            require((HERE/"PATH.md").read_text().count(table)==1,"printed exit figures")
        else:
            print(table,end="\n\n")
