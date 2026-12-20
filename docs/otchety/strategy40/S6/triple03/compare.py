"""Reproduce the triple comparisons exclusively from the local review ledger."""
from pathlib import Path
import hashlib,json,sys
from math import fsum


HERE=Path(__file__).resolve().parent
PIN="b15ec719050ce674f3de8b0557ab33e2604bfc1d0d603e85ba25b156c543fcd5"
DATA=dict(s504=("AT","BI","CX"),s604=("LO","HI","BOX"),s505=("MA","MB","M"))
FIELDS=("gross","fee","net","funding","x","k")


def number(x):
    return str(x) if type(x)!=float else f"{x:.4f}".replace(".",",").replace("-","−")


def table(head,rows):
    def line(cols):
        assert len(cols)==len(head)
        return "| "+" | ".join(map(number,cols))+" |"
    return "\n".join([line(head),line(["---"]+["---:"]*(len(head)-1)),*map(line,rows)])


def values():
    raw=(HERE/"audit01.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==PIN
    event,last=map(json.loads,raw.splitlines())
    assert event["counters"]==[9691,11197,20888] and last["calls"]==0 and last["event"]=="SUCCESS"
    return last["values"]


def near(x,y):
    assert abs(x-y)<2e-10,(x,y)


def direct(t,p,a,b):
    if p=="604":
        per=t["portfolios"]
        fields=[per["H"+a][f]-per[b][f] for f in ("fee","net","x")]
        rows=[r for r in t["contrasts"] if r["a"]=="H"+a and r["b"]==b]
        assert len(rows)==2
        for k,g in zip(("delta_net","delta_X"),fields[1:]):
            near(g*100,fsum(float(r[k]) for r in rows))
        return ["H"+a,b,100*fsum(fields[:2]),-100*fields[0],100*fields[1],100*fields[2]]
    rows=[t["books"][a+"_"+part]["votes"][b] for part in ("R1","R2")]
    gross,fee,net,rf,x=[100*fsum(v[k] for v in rows) for k in ("gross","fee","net","rf","xs")]
    near(gross-fee,net)
    near(net-rf,x)
    return [a,b,gross,-fee,net,x]


def build(v):
    day=[]
    comparison=[]
    add=[]
    risk=[]
    for label,controls in DATA.items():
        p=label[1:]
        name="С"+p[0]+"‑"+p[1:]
        t=v[p]
        portfolios=t["portfolios"]
        ref="REF" if p=="604" else "E_REF"
        base=portfolios[ref]
        assert base["trades"]==(844 if p=="604" else 973)
        x=1 if p=="604" else 2000/2001
        for a,b in zip("ABC",controls):
            d=portfolios[a]
            joint=portfolios["E_"+a]
            for z in (d,joint,base):
                near(z["trades"]*.001*x/17,z["fee"])
                near(z["net"]-z["funding"],z["x"])
                assert z["k"]<0 or z is base
            actual=d["trades"]
            gross=fsum((d["net"],d["fee"]))
            hurdle=10+d["funding"]*170000/(actual*x)
            unit=gross*170000/(actual*x)
            near(170000*d["x"]/(actual*x),unit-hurdle)
            assert unit<10 and d["x"]<d["net"]<0
            key=name+" "+a
            day.append([key,actual,gross*100,d["fee"]*100,d["net"]*100,d["x"]*100,d["k"]*100,unit,hurdle])
            comparison.append([name,*direct(t,p,a,b)])
            dn,dx,dk=[100*(joint[f]-base[f]) for f in ("net","x","k")]
            assert max(dn,dx,dk)<0
            if p!="604":
                near(dn,100*d["net"])
                assert joint["trades"]==actual+base["trades"]
                for k,change in (("net",dn),("xs",dx),("k",dk)):
                    near(change,100*fsum(t["books"]["E_"+a+"_"+r]["votes"][ref][k] for r in ("R1","R2")))
                assert t["economic"]["moves"][a]==0
            else:
                q=t["deletions"]["E_"+a+"_R"]
                near(100*q["total"],dn)
                assert max(q["annual"])<0
                for part in ("R1","R2"):
                    assert t["deletions"]["E_"+a+"_"+part]["two"]<0
            add.append([key,joint["trades"],100*joint["net"],dn,dx,dk,joint["exposure"]-base["exposure"],
                        joint["dd"]-base["dd"]])
            risk.append([key,joint["sh"],joint["annual"],joint["dd"],joint["days"]])
        risk.append([name+" "+ref,base["sh"],base["annual"],base["dd"],base["days"]])
    assert v["504"]["portfolios"]["E_REF"]==v["505"]["portfolios"]["E_REF"]
    yield table(["День","Входы","Валовой","Комиссия","net","X","K","На номинал","Нужно X=0"],day)
    yield table(["Опыт","Отбор","База","Δ до платы","Экономия","Δnet","ΔX"],comparison)
    yield table(["С вечером","Входы","net","Δnet","ΔX","ΔK","Δзанятость","ΔDD"],add)
    yield table(["Книга","Шарп","Год","DD","Дни"],risk)
    prices=v["604"]["portfolios"]
    out=[]
    for a in "ABC":
        p="E_"+a
        q=prices[p]
        n,missing,extra=q["common"]
        day,lost,new,misc,full,div=[100*x for x in q["effects"]]
        near(day-lost+new+misc,full)
        early=[r for r in v["604"]["early"] if r["p"]==p]
        change=fsum(float(e["net"]) for e in early)
        count=sum(int(e["count"]) for e in early)
        prepaid=prices["REF"]["net"]-prices["E_H"+a]["net"]
        near(change/17-prepaid,full/100)
        assert n+missing==844
        out.append([p,missing,extra,day,new-lost+misc,full,count,10000*change/count,170000*prepaid/count])
    yield table(["Книга","Потеряно","Добавлено","День","Смена вечера","Δnet","Раньше","Получено","Нужно"],out)


if __name__=="__main__":
    blocks=list(build(values()))
    if sys.argv[1:]==["verify"]:
        s=(HERE.parent/"TRIPLE03.md").read_text()
        assert all(s.count(x)==1 for x in blocks)
        print(len(blocks),sum(len(b.splitlines())-2 for b in blocks))
    else:
        print("\n\n".join(blocks))
