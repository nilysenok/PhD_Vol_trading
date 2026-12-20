"""Accounting and support identities on summary CSV. Uses no market inputs."""
from decimal import Decimal as D
from aggregate_s603 import one,NAMES,CENTERS,WEIGHT,require,published

EXPECTED=[(a,b) for a,q in CENTERS.items() for b in ("ALL","BOUNCE","REF",q)]
EXPECTED += [("C","EQ"),("IN","ALL"),("BOUNCE","IN"),("UPPER","IN"),("EARLY","BOUNCE"),("BASE","BOUNCE"),("EQ","BASE")]


def matching(table,**keys):
    return [r for r in table if all(r[k]==str(v) for k,v in keys.items())]


def total(table,key):
    return sum((D(x[key]) for x in table),D(0))


def audit(data):
    errors=[]
    def same(a,b):
        err=abs(D(a)-D(b))
        require(err<=D("2e-10"),f"amount {a} versus {b}")
        errors.append(err)
    require(len(data["pairs"])==38 and len(data["support"])==608 and
            len(data["P"])==1485 and len(data["V"])==285,"inventory")
    for i,name in enumerate(NAMES):
        d=one(data["days"],p=name,field="all")
        cost=one(data["C"],i=i,period="R")
        moves=matching(data["time"],path=name)
        trades=matching(data["trades"],p=name,field="all")
        require(len(trades)==int(D(d["buy"])>0),"empty book")
        same(d["net"],sum(D(d[k]) for k in ("gn","gi","b","dv"))-D(d["fee"]))
        same(d["xs"],D(d["net"])-D(d["rf"]))
        same(d["fee"],D(d["u"])*D("0.0005"))
        require(total(moves,"filled")==D(d["buy"])==total(moves,"same_open")==total(trades,"n"),
                "purchases")
        for key in ("net","fee","xs"):
            same(d[key],cost[key])
            same(d[key],total(trades,key))
        for field in ("year","t","quarter","period","month","regime","vol","liq","losses","phase"):
            amounts=matching(data["days"],p=name,field=field)
            same(total(amounts,"net"),d["net"])
            require(total(amounts,"n")==D(d["n"]),"calendar length")
        for pct in (1,5,10):
            rank=one(data["S"],i=i,p=pct)
            same(D(rank["k"])+D(rank["top"]),d["net"])
            if pct==5:
                same(rank["k"],total(trades,"k"))
        for part in ("R1","R2"):
            count=matching(moves,part=part)
            ready=matching(data["signals"],field="start",part=part)
            empty=[r for r in matching(data["gaps"],field="state",part=part) if r["key"]!="READY"]
            require(len(ready)==4 and len(empty)==2,"signal bins")
            for key,metric in (("keys","n"),("bought_"+name,"filled"),("raw_"+name,"allowed")):
                require(total(ready+empty,key)==total(count,metric),"signal counts")
            for field in ("origin","reach","class_c","quarter","side","length","touch","friday","concentrated",
                          "j","last_only","inside","middle","above","first_q","first_z","q_above","z_above"):
                other=matching(data["signals"],part=part,field=field)
                require(total(ready,"bought_"+name)==total(other,"bought_"+name)
                        and total(ready,"keys")==total(other,"keys"),"pathway")
                same(total(ready,"net_"+name),total(other,"net_"+name))
            same(total(ready+empty,"net_"+name),total(matching(data["trades"],p=name,
                 field="part",key=part),"net")*WEIGHT)
    for a,b in EXPECTED:
        grouped=matching(data["causes"],a=a,b=b)
        for part in ("R1","R2"):
            row=one(data["pairs"],a=a,b=b,part=part)
            split=matching(data["composition"],a=a,b=b,part=part)
            require(len(split)==5,"carry")
            for field in ("net","K","X"):
                change=D(row["delta_"+field])
                same(change,D(row[field+"_a"])-D(row[field+"_b"]))
                if field!="X":
                    same(change,total(split,field))
            for side,p in zip("ab",(a,b)):
                counts=matching(data["time"],path=p,part=part)
                require(total(matching(grouped,part=part),"entries_"+side)==total(counts,"filled"),
                        "attribution")
                same(row["X_"+side],D(one(data["days"],p=p,field="part",key=part)["xs"])*WEIGHT)
            mandatory={"left","right","bought_left","bought_right"} if b in ("REF","EQ") else {
                       "both","right","bought_inside","bought_right"}
            if a not in CENTERS:
                mandatory=set()
            sg=matching(data["support"],center=a,control=b,part=part)
            require(len(sg)==16 and {r["group"] for r in sg if r["mandatory"]=="True"}==mandatory,
                    "required groups")
            for r in sg:
                require((r["status"]=="PASS")==(int(r["dates"])>=20 and int(r["tickers"])>=5),
                        "group status")
        for side,p in zip("ab",(a,b)):
            cost=one(data["C"],i=NAMES.index(p),period="R")
            same(total(grouped,"net_"+side),D(cost["net"])*WEIGHT)
            for pct in (1,5,10):
                items=matching(data["V"],a=NAMES.index(a),b=NAMES.index(b),p=pct)
                rank=one(data["S"],i=NAMES.index(p),p=pct)
                require(len(items)==5 and total(items,"out_"+side)+total(items,"both")==D(rank["removed"]),
                        "excluded")
                same(total(items,"net_"+side),cost["net"])
                same(total(items,"k_"+side),rank["k"])
    check_matched(data,same)
    return len(errors),max(errors)


def check_matched(data,same):
    m=data["matched"]
    omissions=data["omissions"]
    require(len(m)==129 and len(omissions)==52,"sensitivity")
    for p in ("R1","R2"):
        y=4 if p=="R1" else 3
        years=set(map(str,range(2015,2019) if p=="R1" else range(2019,2022)))
        for a,b in EXPECTED[:13]:
            for f in ("X","K"):
                r=one(omissions,a=a,b=b,part=p,metric=f)
                require(0<=int(r["Y"])<=int(r["active"])==y and 0<=int(r["P"])<=17,"omissions")
        for a,b in CENTERS.items():
            items=matching(m,center=a,part=p)
            symbols={r["key"] for r in matching(data["days"],p=b,field="t")}
            require(len(symbols)==17 and len(items)==18+y and
                    {r["exclusion"] for r in items}==symbols|years|{"all"},"omission IDs")
            all_rows=one(items,exclusion="all")
            field="class_c" if a=="C" else "start" if a=="A" else "origin"
            cases=matching(data["signals"],part=p,field=field)
            if a=="A":
                tags=[["both"],["close"]]
            elif a=="B":
                tags=[["upper"],["none"]]
            else:
                tags=[["C_high","C_low"],["EQ_high","EQ_low"]]
            for group,keys in zip(("left","right"),tags):
                n=total([r for r in cases if r["key"] in keys],"bought_"+b)
                require(int(all_rows["all_"+group+"_buys"])==n,"matched before intersection")
            for r in items:
                w=int(r["weight"])
                require(0<=int(r["cells"])<=w and (w==0)==(int(r["cells"])==0),"weights")
                for side in ("left","right"):
                    for key in ("dates","papers","buys"):
                        name=side+"_"+key
                        require(0<=int(r[name])<=int(r["all_"+name])<=int(all_rows["all_"+name]),
                                "match counts")
                    for prefix in ("","all_"):
                        tag=prefix+side+"_"
                        require(int(r[tag+"below"])+int(r[tag+"above"])==
                                (int(r[tag+"buys"]) if a=="C" else 0),"losing mean")
                    require(w<=int(r[side+"_buys"]),"empty side")
                    enough=int(r[side+"_dates"])>=20 and int(r[side+"_papers"])>=5
                    require(str(enough)==r[side+"_enough"],"support")
                if not w:
                    require(all(not r[k] for k in ("m1","m2","sign","D")),"undefined")
                    continue
                same(D(r["m1"])-D(r["m2"]),r["D"])
                require(D(r["sign"])==(D(r["D"])>0)-(D(r["D"])<0),"sign")
                if r["exclusion"]=="all":
                    same(sum(D(r["diff_"+f]) for f in ("gn","gi","b","dv"))-D(r["diff_fee"]),r["diff_net"])
                    same(D(r["diff_net"])-D(r["diff_rf"]),r["diff_xs"])
                    require(abs(D(r["diff_net"])-D(r["D"]))<=D("2e-8"),"matched money")


if __name__=="__main__":
    print(audit(published()))
