"""Accounting and support identities on summary CSV. Uses no market inputs."""
from decimal import Decimal as D
from aggregate_s602 import one,NAMES,CENTERS,WEIGHT,require,published

EXPECTED=[(a,b) for a,q in CENTERS.items() for b in ("ALL","N","REF",q)]
EXPECTED += [("N","ALL"),("TT","TZ"),("BT","BZ")]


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
            ready=matching(data["signals"],field="votes",part=part)
            empty=matching(data["gaps"],field="gap_kind",part=part)
            require(len(ready)==18 and len(empty)==4,"signal bins")
            for key,metric in (("keys","n"),("bought_"+name,"filled"),("raw_"+name,"allowed")):
                require(total(ready+empty,key)==total(count,metric),"signal counts")
            for field in ("turn","cross","attempt","vote_end"):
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
            mandatory={"left","right","bought_left","bought_right"} if b in ("REF","TT","TZ") else {
                       "both","right","bought_inside","bought_right"}
            if a not in CENTERS or (a,b)==("BT","BZ"):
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
    return len(errors),max(errors)


if __name__=="__main__":
    print(audit(published()))
