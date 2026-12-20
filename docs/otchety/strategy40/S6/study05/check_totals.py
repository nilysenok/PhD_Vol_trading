"""Reconcile already published CSV summaries, including rank changes and carried allocations."""
from decimal import Decimal as D
from itertools import combinations
from aggregate_s605 import one,NAMES,CENTERS,WEIGHT,require,published,BOTH,screens,PAIRS,EXTRA


EXPECTED=PAIRS+EXTRA


def matching(table,**keys):
    return [r for r in table if all(r[k]==str(v) for k,v in keys.items())]


def total(table,key):
    return sum((D(x[key]) for x in table),D(0))


def audit(data):
    from check_conditional import orientation,precision,multiplicity
    errors=[]
    def same(a,b):
        err=abs(D(a)-D(b))
        require(err<=D("2e-10"),f"amount {a} versus {b}")
        errors.append(err)
    require(len(data["pairs"])==56 and len(data["support"])==948 and
            len(data["P"])==4131 and len(data["V"])==420,"inventory")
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
        owned=matching(data["duration"],path=name)
        require(total(owned,"n")==D(d["buy"]) and
                total(matching(owned,marked="True"),"n")==total(moves,"unclosed"),"durations")
        require(total(moves,"filled")-total(moves,"unclosed")==D(d["sell"]),"sales")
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
            x=matching(moves,part=part)
            for table in ("execution","state"):
                h=matching(data[table],path=name,part=part)
                for key in ("n","filled","allowed","selected","unclosed","late","zero_v","changed"):
                    require(total(h,key)==total(x,key),"order status")
                same(total(h,"wait"),total(x,"wait"))
                same(total(h,"paid_wait"),total(x,"paid_wait"))
            signals=matching(data["signals"],part=part)
            ref=matching(data["state"],path=name,part=part,state="READY")
            by={}
            for r in signals:
                by.setdefault(r["field"],[]).append(r)
            for items in by.values():
                for k,field in (("keys","n"),("raw_"+name,"allowed"),("bought_"+name,"filled")):
                    require(total(items,k)==total(ref,field),"signal categories")
                if name!="REF":
                    tr=matching(data["trades"],p=name,field="part",key=part)
                    same(total(items,"net_"+name),total(tr,"net")*WEIGHT)
    compare_paths(data,same)
    precision(data)
    orientation(data,same)
    multiplicity(data,same)
    require(len(screens(data))==18,"gates")
    return len(errors),max(errors)


def compare_paths(data,same):
    for a,b in EXPECTED:
        grouped=matching(data["causes"],a=a,b=b)
        for part in BOTH:
            row=one(data["pairs"],a=a,b=b,part=part)
            split=matching(data["composition"],a=a,b=b,part=part)
            require(len(split)==5,"decomposition")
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
                require(total(g,"n")==total(counts,"n") and total(g,"entries_"+side)==total(counts,"filled"),
                        "order decomposition")
                tr=matching(data["trades"],p=p,field="part",key=part)
                same(total(g,"net_"+side),total(tr,"net")*WEIGHT)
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
    for i,j in combinations(range(18),2):
        for field in ("gn","gi","b","dv","fee","net","xs","common","overlap"):
            for count in ("n","loss"):
                require(sum(int(by[i,j,part,field][count]) for part in BOTH)==int(by[i,j,"R",field][count]),
                        "risk coverage")


if __name__=="__main__":
    print(audit(published()))
