"""Recompute the printed rows solely from the signed review receipt."""
from pathlib import Path
from math import fsum
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
DIGEST="4b78bf92890efa48ffd98fa6205041e5afe65d9841e82eee53e8d567d700d069"


def require(x):
    if not x:
        raise ValueError("review")


def fmt(x):
    if type(x)==float:
        return f"{x:.4f}".replace(".",",").replace("-","−")
    return str(x)


def tables():
    raw=(HERE/"result04.jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest()==DIGEST)
    data={x["event"]:x for x in map(json.loads,raw.splitlines())}
    require(data["PASS"]["equalities"]==18512 and data["PASS"]["maximum"]<4.55e-13)
    require(all(x["calls"]==0 for x in data.values()))
    c,m,g=data["CONDITIONS"],data["MONEY"],data["GRAPH"]
    require(c["ready"]==[[17731,13975],[13311,12558]])
    require([c[k]["supported"] for k in ("support","required","removals")]==[36,26,658])
    require(all(not c[k]["unstable"] for k in ("support","required","removals")))
    require([c[k]["empty"] for k in ("support","required","removals")]==[12,4,276])
    require(data["PASS"]["pairs"]==186 and data["PASS"]["books"]==26)
    require(data["SEALED"]["rows"]==23531 and len(data["SEALED"]["files"])==38)
    stats=data["MASKS"]["tests"]
    require(len(stats)==6 and all(x[4]==1 for x in stats.values()) and
            stats["B7"][:2]==[8,8] and stats["B4"][:2]==[2,2])
    require(all(stats["B"+j][1]<stats[b+j][1] for b in "AC" for j in "74"))
    require(g["front"]==["E_REF","AH","A","C"] and g["edges"]==105)
    def table(labels,records):
        yield [s.replace("_"," ") for s in labels]
        yield ["---"]*len(labels)
        for r in records:
            require(len(r)==len(labels))
            yield r
    def pairs(book,part):
        e,=[z for z in m["tests"] if z["stage"]["book"]==book and z["stage"]["part"]==part]
        return e
    t=m["totals"]
    movement=[]
    amount=[]
    added=[]
    ranks=[]
    for b,f in zip("ABC",["TA","BY","TC"]):
        day=t[b]
        full="E_"+b
        for p in ("R1","R2"):
            rows=[z for z in data["DISTRIBUTION"]["movements"] if z["book"]==b and z["part"]==p]
            x,y=pairs(b,p),pairs(full,p)
            n=sum(r["n"] for r in rows)
            require(n==x["cash"]["buy"] and all(n==sum(r[k+"_n"] for r in rows)
                    for k in ("before","gap","queue","holding")))
            diff=y["comparison"]["E_REF"]
            require(abs(diff["net"]-x["cash"]["net"])<2e-12 and
                    abs(y["cash"]["day"]-x["cash"]["entry_net"])<2e-12)
            require(x["stage"]["required"]==y["stage"]["required"]==
                    ("INSUFFICIENT" if b=="C" else "REJECT") and not y["stage"]["money"])
            movement.append([b,p,n,*[10000*fsum(r[k+"_sum"] for r in rows)/n
                            for k in ("gap","before","queue","holding")],*[100*diff[k] for k in ("net","xs","k")]])
        unit=17*10000/float(2000/2001)/day["buy"]
        require(day["buy"]==day["sell"] and abs(unit*day["fee"]-10)<2e-12)
        compare=m["controls"][b+"~"+f]
        amount.append([b,int(day["buy"]),*[unit*day[k] for k in ("gross","net","xs")],f,
                     compare["gross"]*100,-compare["fee"]*100,compare["net"]*100])
        d=m["controls"][full+"~E_REF"]
        require(abs(day["net"]-d["net"])<2e-12)
        pos=data["DISTRIBUTION"]["axes"][full+"/E_REF/R"]["net"]
        added.append([full,*[d[k]*100 for k in ("net","xs","k")],(day["k"]-d["k"])*100,
                      g["scores"][full]["removed"],g["scores"][b]["removed"]+g["scores"]["E_REF"]["removed"],
                      pos[0]["above"],pos[1]["above"]])
    for key in ("E_REF","E_A","E_B","E_C"):
        q,v=g["scores"][key],m["reserve"][key]
        ranks.append([key,*[q[k] for k in ("sh","annual","dd","days")],v["wanted"],v["strict"],v["reserve_denied"]])
    margins=[]
    records={(r["book"],r["part"]):r for r in c["items"] if r["required"]}
    omitted=records["A_T","R1"]["removed"]
    require(omitted["count"]==omitted["supported"]==21 and omitted["signs"]["1.0"]==5)
    for k in ["A_T","A_H","A_G","B_Y","B_F","B_T","B_G","C_T","C_L","C_H","C_G"]:
        z=[k]
        for p in ("R1","R2"):
            r,q=records[k,p],records["E_"+k,p]
            require(all(r[col]==q[col] for col in ("counts","audit","status","removed","weight")))
            require(r["contrasts"][1:]==q["contrasts"][1:])
            if r["weight"]:
                require(abs(r["contrasts"][0]-q["contrasts"][0])<4.02e-17)
            z.extend([r["weight"],"/".join(str(u[1]) for u in r["counts"][2:]),
                      1e4*r["contrasts"][0] if r["weight"] else "∅","да" if r["status"]=="SUPPORTED" else "нет"])
        margins.append(z)
    yield from table("Ветвь Часть Покупки Разрыв До_покупки Ожидание Владение Δnet ΔX ΔK".split(),movement)
    yield from table("Ветвь Покупки До_платы net X Контроль Δgross −Δfee Δnet".split(),amount)
    yield from table("Ветвь Δnet ΔX ΔK Δснятия Вместе Порознь Лет+ Бумаг+".split(),added)
    yield from table("Правило Sharpe Год DD Дни Покупки Сохранены Отказы_резерва".split(),ranks)
    yield from table("Условие Масса₁ Даты₁ D₁ Охват₁ Масса₂ Даты₂ D₂ Охват₂".split(),margins)


def check():
    lines=["| "+" | ".join(map(fmt,r))+" |" for r in tables()]
    if sys.argv[1:]==["preview"]:
        print("\n".join(lines))
    else:
        require(sys.argv[1:]==[] and lines==[r for r in (HERE/"RESULT.md").read_text().splitlines() if r.startswith("|")])
        print("PASS 5 tables, 27 records")


if __name__=="__main__":
    check()
