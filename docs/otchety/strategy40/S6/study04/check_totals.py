"""Reconcile already published CSV summaries, including rank changes and carried allocations."""
from decimal import Decimal as D
from itertools import combinations
from aggregate_s604 import one,NAMES,CENTERS,WEIGHT,require,published,BOTH,ACTIVE,screens

NESTED=[pair for x,s in CENTERS.items() for pair in (
        ("H"+x,s),("H"+x,"Q"),(x,"Q"),("E_H"+x,"E_Q"),("E_"+x,"E_Q"))]
EXITS=[(p+x,p+"H"+x) for x in CENTERS for p in ("","E_")]
ADDED=[("E_"+x,"REF") for x in CENTERS]
EXPECTED=NESTED+EXITS+ADDED+[("HB","ZB")]


def matching(table,**keys):
    return [r for r in table if all(r[k]==str(v) for k,v in keys.items())]


def total(table,key):
    return sum((D(x[key]) for x in table),D(0))


def audit(data):
    from check_contrasts import support_tests
    errors=[]
    def same(a,b):
        err=abs(D(a)-D(b))
        require(err<=D("2e-10"),f"amount {a} versus {b}")
        errors.append(err)
    require(len(data["pairs"])==50 and len(data["support"])==192 and
            len(data["P"])==4617 and len(data["V"])==375,"inventory")
    for i,name in enumerate(NAMES):
        d=one(data["days"],p=name,field="all")
        cost=one(data["C"],i=i,period="R")
        moves=matching(data["time"],path=name)
        trades=matching(data["trades"],p=name,field="all")
        require(len(trades)==int(D(d["buy"])>0),"empty book")
        same(d["net"],sum(D(d[k]) for k in ("gn","gi","b","dv"))-D(d["fee"]))
        same(d["xs"],D(d["net"])-D(d["rf"]))
        same(d["fee"],D(d["u"])*D("0.0005"))
        require(total(moves,"filled")==D(d["buy"])==total(trades,"n"),"purchases")
        same(total(moves,"commission"),d["fee"])
        same(total(moves,"hold")+total(moves,"delay")+total(moves,"dividends")-total(moves,"commission"),d["net"])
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
        for part in BOTH:
            for stage in (["NIGHT"] if i==0 else ["DAY","NIGHT"] if i>11 else ["DAY"]):
                session=dict(path=name,part=part,session=stage)
                x=matching(moves,**session)
                for table in ("execution","state","priority"):
                    h=matching(data[table],**session)
                    for key in ("n","filled","allowed","selected","over6","unclosed","early"):
                        require(total(h,key)==total(x,key),"order status")
                if i>11 and stage=="NIGHT":
                    require(total(x,"allowed")==total(matching(data["time"],path="REF",part=part),"allowed"),
                            "evening rights")
                if stage=="DAY" and i<12:
                    masks=matching(data["signals"],part=part)
                    state=matching(masks,field="state")
                    for source,field in (("n","n"),("filled_"+name,"filled"),("raw_"+name,"allowed")):
                        require(total(state,source)==total(x,field),"signal counts")
                    for field in {v["field"] for v in masks}:
                        other=matching(masks,field=field)
                        for k in ("n","raw_"+name,"filled_"+name):
                            require(total(state,k)==total(other,k),"categories")
                        same(total(state,"net_"+name),total(other,"net_"+name))
    compare_paths(data,same)
    support_tests(data,same)
    require(len(screens(data))==19,"gates")
    return len(errors),max(errors)


def compare_paths(data,same):
    for a,b in EXPECTED:
        grouped=matching(data["causes"],a=a,b=b)
        for part in BOTH:
            row=one(data["pairs"],a=a,b=b,part=part)
            split=matching(data["composition"],a=a,b=b,part=part)
            require(len(split)==7,"decomposition")
            for field in ("net","K","X"):
                change=D(row["delta_"+field])
                same(change,D(row[field+"_a"])-D(row[field+"_b"]))
                if field!="X":
                    same(change,total(split,field))
                else:
                    rf=[D(one(data["days"],p=p,field="part",key=part)["rf"]) for p in (a,b)]
                    same(change,D(row["delta_net"])-(rf[0]-rf[1])*WEIGHT)
            for side,p in zip("ab",(a,b)):
                counts=matching(data["time"],path=p,part=part)
                g=matching(grouped,part=part)
                for stage in set(x["session"] for x in grouped):
                    subset=matching(g,session=stage)
                    other=matching(counts,session=stage)
                    for field in ("allowed","selected","live_day","sold","prior","submitted"):
                        require(total(subset,field+"_"+side)==total(other,field),"flow counts")
                    net=total(other,"hold")+total(other,"delay")+total(other,"dividends")-total(other,"commission")
                    same(total(subset,"net_"+side),net)
                days=one(data["days"],p=p,field="part",key=part)
                for field,key in (("X","xs"),("net","net")):
                    same(row[field+"_"+side],D(days[key])*WEIGHT)
        for side,p in zip("ab",(a,b)):
            cost=one(data["C"],i=NAMES.index(p),period="R")
            for pct in (1,5,10):
                items=matching(data["V"],a=NAMES.index(a),b=NAMES.index(b),p=pct)
                rank=one(data["S"],i=NAMES.index(p),p=pct)
                require(len(items)==5 and total(items,"out_"+side)+total(items,"both")==D(rank["removed"]),
                        "excluded")
                same(total(items,"net_"+side),cost["net"])
                same(total(items,"k_"+side),rank["k"])
    by={}
    for r in data["P"]:
        key=(int(r["i"]),int(r["j"]),r["part"],r["field"])
        require(key not in by and 0<=int(r["loss"])<=int(r["n"]),"joint risks")
        by[key]=r
    for i,j in combinations(range(19),2):
        for field in ("gn","gi","b","dv","fee","net","xs","common","overlap"):
            for count in ("n","loss"):
                require(sum(int(by[i,j,part,field][count]) for part in BOTH)==int(by[i,j,"R",field][count]),
                        "risk coverage")


if __name__=="__main__":
    print(audit(published()))
